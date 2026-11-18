# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""``fit``: one training run of a pack's ``Trainer`` through PyTorch Lightning (one process, or one torchrun rank).

The run uses the device the pack loaded its model on (``cpu`` or ``cuda:N``; under torchrun each rank's), the
trainer's precision, accumulation, clipping and epochs, and writes into the job's output:

* ``resume.ckpt``: the training state at the end of every ``checkpoint_interval``-th epoch (the experiment's
  ``train.checkpoint_interval``; 1 without one), written straight to its file (``FileCheckpointIO``). A run resumes
  at an epoch boundary from ``train.resume_training_checkpoint_path`` or, without one, from the output's own
  ``resume.ckpt`` (a re-run of a cancelled Job continues where it stopped);
* ``training.json``: one record per epoch;
* ``model.pth``: the trainer's ``save_checkpoint``, written by rank zero only after every epoch finished, so a
  cancelled, failed or interrupted run never publishes one;
* ``tracking/``: the experiment tracker's run, when the experiment enables one (``loggers``).
"""
from collections.abc import Mapping
import logging
import os
from pathlib import Path
from typing import Any

from lightning_fabric.plugins.io.torch_io import TorchCheckpointIO
import pytorch_lightning as pl
from pytorch_lightning.callbacks import ModelCheckpoint
from pytorch_lightning.strategies import DDPStrategy
from pytorch_lightning.trainer.states import TrainerStatus
import torch

from khai.core.cv.schema.packs import OutputFile
from khai.core.cv.vocab import Device
from khai_pytorch.ops.lightning import loggers as tracking
from khai_pytorch.ops.lightning.data import process_rank
from khai_pytorch.ops.lightning.module import KhaiLightningModule

PRECISION = {"fp32": "32-true", "fp16": "16-mixed", "bf16": "bf16-mixed"}   # trainer precision -> Lightning's
TRAINING_STATE = OutputFile.TRAINING_STATE.value
LOG = logging.getLogger(__name__)


def _train_section(config: Mapping[str, Any]) -> Mapping[str, Any]:
    """The experiment's ``train`` section (empty for packs configured with flat settings)."""
    section = config.get("train")
    return section if isinstance(section, Mapping) else {}


def resume_checkpoint(config: Mapping[str, Any], output: Path) -> str | None:
    """The training state to resume from: ``train.resume_training_checkpoint_path``, else the output's own
    ``resume.ckpt``, else None. Raises ValueError for a configured path that is not a file.
    """
    configured = _train_section(config).get("resume_training_checkpoint_path")
    if configured:
        if not Path(configured).is_file():
            raise ValueError(f"train.resume_training_checkpoint_path is not a file: {configured}")
        return str(configured)
    own = output / TRAINING_STATE
    return str(own) if own.is_file() else None


class FileCheckpointIO(TorchCheckpointIO):
    """Lightning's checkpoint I/O, writing a checkpoint straight to a file beside its path, then renaming it over the
    path. Lightning's own first serializes the whole checkpoint into an in-memory buffer, which takes as much host RAM
    as the file: the weights and the optimizer state.
    """

    def save_checkpoint(self, checkpoint: dict[str, Any], path: Any, storage_options: Any = None) -> None:
        if storage_options is not None:
            raise TypeError(f"{type(self).__name__} takes no storage_options")
        target = Path(path)
        target.parent.mkdir(parents=True, exist_ok=True)
        partial = target.with_name(f"{target.name}.partial-{os.getpid()}")
        try:
            torch.save(checkpoint, partial)
            partial.replace(target)
        finally:
            partial.unlink(missing_ok=True)


def _devices(model: torch.nn.Module, trainer: Any) -> dict[str, Any]:
    """Lightning's accelerator, devices, nodes and strategy: the model's device, one process per device under
    torchrun.
    """
    device = next(model.parameters()).device
    _, world = process_rank()
    accelerator = "gpu" if device.type == Device.CUDA else "cpu"
    if world == 1:
        devices = [device.index or 0] if device.type == Device.CUDA else 1
        return {"accelerator": accelerator, "devices": devices, "num_nodes": 1, "strategy": "auto"}
    nodes = trainer.num_nodes()
    if device.type == Device.CUDA:
        devices = list(_train_section(trainer.config).get("gpu_ids") or range(world // nodes))
    else:
        devices = world // nodes
    strategy = DDPStrategy(find_unused_parameters=trainer.find_unused_parameters(),
                           process_group_backend="nccl" if device.type == Device.CUDA else "gloo")
    return {"accelerator": accelerator, "devices": devices, "num_nodes": nodes, "strategy": strategy}


def build_trainer(trainer: Any, model: torch.nn.Module, output: Path, epochs: int, loggers: list[Any]) -> pl.Trainer:
    """The ``pl.Trainer`` of one run of ``trainer`` (a ``khai.op.Trainer``)."""
    precision = trainer.precision()
    if precision not in PRECISION:
        raise ValueError(f"Unsupported training precision {precision!r}; choose one of {sorted(PRECISION)}")
    interval = int(_train_section(trainer.config).get("checkpoint_interval", 1))
    state = ModelCheckpoint(dirpath=output, filename=Path(TRAINING_STATE).stem, every_n_epochs=interval,
                            save_on_train_epoch_end=True, save_top_k=1, enable_version_counter=False)
    clip = trainer.clip_norm
    return pl.Trainer(**_devices(model, trainer), precision=PRECISION[precision], max_epochs=epochs,
                      accumulate_grad_batches=trainer.accumulation_steps(),
                      gradient_clip_val=clip, gradient_clip_algorithm="norm" if clip is not None else None,
                      logger=loggers or False, callbacks=[state], plugins=[FileCheckpointIO()],
                      default_root_dir=str(output),
                      log_every_n_steps=int(_train_section(trainer.config).get("log_every_n_steps", 50)),
                      enable_progress_bar=False, enable_model_summary=False, num_sanity_val_steps=0,
                      limit_val_batches=0, use_distributed_sampler=False)


def fit(trainer: Any, job: Any) -> Path:
    """Train ``trainer.model`` on ``job`` (a ``TrainingJob``); return ``model.pth`` inside ``job.output``."""
    output = Path(job.output)
    output.mkdir(parents=True, exist_ok=True)
    epochs = trainer.default_epochs() if job.epochs is None else job.epochs
    if not job.rows or trainer.batch_size() < 1 or trainer.accumulation_steps() < 1 or epochs < 1:
        raise ValueError("Training needs samples and positive batch size, accumulation and epochs")
    trainer.setup()
    optimizer = trainer.build_optimizer()
    module: KhaiLightningModule | None = None
    loader = trainer.train_dataloader(job, lambda: module.trainer.current_epoch)
    steps = epochs * -(-len(loader) // trainer.accumulation_steps())
    module = KhaiLightningModule(trainer, optimizer, trainer.build_scheduler(optimizer, steps), loader, epochs, output)
    resume = resume_checkpoint(trainer.config, output)
    loggers = tracking.build_loggers(trainer.config, output) if process_rank()[0] == 0 else []
    lightning = build_trainer(trainer, module.network, output, epochs, loggers)
    device, failed = next(module.network.parameters()).device, True
    try:
        if resume is not None:
            LOG.info("resuming %s training from %s", trainer.model_id, resume)
        lightning.fit(module, ckpt_path=resume, weights_only=True)
        failed = lightning.state.status != TrainerStatus.FINISHED
    finally:
        module.network.to(device)   # Lightning's teardown moves the model to the CPU; the pack keeps its device
        tracking.finish(loggers, output, failed)
    if failed:
        raise RuntimeError(f"{trainer.model_id} training stopped before it finished ({lightning.state.status.value})")
    destination = output / trainer.checkpoint_name
    if lightning.is_global_zero:
        trainer.save_checkpoint(destination)
        module.write_records()
    lightning.strategy.barrier()
    return destination


__all__ = ["PRECISION", "FileCheckpointIO", "build_trainer", "fit", "resume_checkpoint"]
