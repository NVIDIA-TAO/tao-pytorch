# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""KhaiLightningModule: the ``LightningModule`` a pack's ``Trainer`` component trains through.

The pack's trainer keeps its hooks (``training_step(sample) -> loss``, ``build_optimizer`` ...); this module turns them
into Lightning's automatic optimization with KHAI's rules:

* a forward pass's loss is averaged over its accumulation group, including a smaller last group (Lightning divides
  every pass by ``accumulate_grad_batches``; the module rescales the last group's passes);
* a non-finite loss (and, when the trainer asks, a non-finite gradient) stops training with ``ValueError``;
* the LR scheduler steps after each optimizer step that really happened (an fp16 overflow skips it);
* each pass ticks the Job's progress (which may raise ``Cancelled``); each epoch's sample-weighted mean loss and the
  trainer's ``on_epoch_end`` metrics become one ``training.json`` record, ``ModelPack.report_epoch`` and logger metrics;
* ``resume.ckpt`` (``ModelCheckpoint``) carries the records, the schedule, the optimizer-step count and the trainer's
  own state; resuming checks that the checkpoint is this model's and that the trainer accepts its configuration.

The pack keeps placing its inputs: batches reach ``training_step`` as the DataLoader made them.
"""
from collections.abc import Mapping
import json
from pathlib import Path
from typing import Any

import pytorch_lightning as pl
import torch

from khai.core.cv.schema.packs import OutputFile
from khai.core.cv.validation import atomic_json
from khai.core.cv.vocab import Operation
from khai_pytorch.ops.lightning.data import Batch
from khai.op.progress import Update

STATE_KEY = "khai"          # the KHAI section of a Lightning checkpoint
STATE_VERSION = 1           # its version; other versions are refused
TRAIN_PHASE = Operation.TRAIN.value
TRAINING_LOG = OutputFile.TRAINING_LOG.value


class KhaiLightningModule(pl.LightningModule):
    """Train ``trainer.model`` with the hooks of ``trainer`` (a ``khai.op.Trainer``) for ``epochs`` epochs,
    writing ``training.json`` into ``output``.
    """

    def __init__(self, trainer: Any, optimizer: Any, scheduler: Any, loader: Any, epochs: int, output: Path) -> None:
        super().__init__()
        if not isinstance(trainer.model, torch.nn.Module):
            raise TypeError(f"{trainer.model_id}: Lightning training needs a torch.nn.Module model")
        self.network = trainer.model
        self.component, self.optimizer, self.scheduler, self.loader = trainer, optimizer, scheduler, loader
        self.epochs, self.output = epochs, Path(output)
        self.records: list[dict[str, Any]] = []
        self.optimizer_steps = 0
        self._loss_sum, self._samples, self._batches = 0.0, 0, 0

    def configure_optimizers(self) -> Any:
        """The trainer's optimizer (its scheduler is stepped here, after each real optimizer step)."""
        return self.optimizer

    def train_dataloader(self) -> Any:
        """The trainer's training batches."""
        return self.loader

    def transfer_batch_to_device(self, batch: Any, device: torch.device, dataloader_idx: int) -> Any:
        """The pack places its inputs (as its ``training_step`` always has)."""
        return batch

    def on_train_epoch_start(self) -> None:
        """Start an epoch: the trainer's hook, a fresh loss sum, this epoch's batch count."""
        self.component.on_epoch_start(self.current_epoch)
        self._loss_sum, self._samples = 0.0, 0
        self._batches = len(self.loader)

    def _group_size(self, position: int) -> int:
        """Forward passes in the accumulation group of pass ``position``; the last group may be smaller."""
        accumulation = self.trainer.accumulate_grad_batches
        return min(accumulation, self._batches - (position // accumulation) * accumulation)

    def training_step(self, batch: Any, batch_idx: int) -> torch.Tensor:
        """One forward pass: the trainer's loss, checked finite, ticked into the Job's progress, scaled for its group."""
        sample, size = (batch.sample, batch.size) if isinstance(batch, Batch) else (batch, 1)
        self.component.on_batch_start(self.current_epoch, batch_idx)
        loss = self.component.training_step(sample)
        if not torch.isfinite(loss):
            raise ValueError(f"{self.component.model_id} training produced a nonfinite loss")
        self._loss_sum += loss.detach().item() * size
        self._samples += size
        self.component.progress.tick(Update(TRAIN_PHASE, step=batch_idx + 1, of=self._batches, epoch=self.current_epoch + 1,
                                            metrics={"loss": self._loss_sum / self._samples}))
        if self.loggers:
            self.log("train/loss", loss.detach(), on_step=True, on_epoch=False, batch_size=size)
        # Lightning divides every pass by accumulate_grad_batches; a smaller last group averages its own passes.
        return loss * (self.trainer.accumulate_grad_batches / self._group_size(batch_idx))

    def on_before_optimizer_step(self, optimizer: Any) -> None:
        """Refuse non-finite gradients (after AMP unscaling) when the trainer asks for it."""
        if self.component.finite_gradients_required() and any(
                parameter.grad is not None and not torch.isfinite(parameter.grad).all() for parameter in self.network.parameters()):
            raise ValueError(f"{self.component.model_id} training produced nonfinite gradients")

    def optimizer_step(self, epoch: int, batch_idx: int, optimizer: Any, optimizer_closure: Any = None) -> None:
        """Step the optimizer; then, unless an fp16 overflow skipped the step, the scheduler and the trainer's hook."""
        scaler = getattr(self.trainer.precision_plugin, "scaler", None)
        before = scaler.get_scale() if scaler is not None else None
        optimizer.step(closure=optimizer_closure)
        if scaler is not None and scaler.get_scale() < before:
            return
        if self.scheduler is not None:
            self.scheduler.step()
        self.optimizer_steps += 1
        if self.loggers:
            self.log("train/lr", optimizer.param_groups[0]["lr"], on_step=True, on_epoch=False)
        self.component.on_optimizer_step(self.optimizer_steps)

    def on_train_epoch_end(self) -> None:
        """Record the epoch: its mean sample loss over every rank and the trainer's epoch metrics."""
        totals = torch.tensor([self._loss_sum, float(self._samples)], dtype=torch.float64, device=self.device)
        totals = self.trainer.strategy.reduce(totals, reduce_op="sum")
        loss = (totals[0] / totals[1].clamp_min(1)).item()
        metrics = dict(self.component.on_epoch_end(self.current_epoch, loss) or {})
        record = {"epoch": self.current_epoch + 1, "epochs": self.epochs, "loss": loss, **metrics}
        self.records.append(record)
        if self.trainer.is_global_zero:
            self.component.pack.report_epoch(record["epoch"], self.epochs, loss=loss, **metrics)
            self.write_records()
        if self.loggers:
            self.log_dict({"train/epoch_loss": loss, **{f"val/{name}": float(value) for name, value in metrics.items()}},
                          on_step=False, on_epoch=True, rank_zero_only=True)

    def on_train_end(self) -> None:
        """Drop the optimizer state once training ended (``resume.ckpt`` holds it): Lightning's teardown would copy it
        to host RAM, twice the weights' size with Adam. Stop the training loader's workers too: Lightning ends an epoch
        by its batch count, so they live until its teardown, which first copies the model to host RAM beside them.
        """
        for optimizer in self.trainer.optimizers:
            optimizer.state.clear()
        self.trainer.fit_loop.teardown()

    def write_records(self) -> None:
        """``training.json``: one record per finished epoch."""
        atomic_json(self.output / TRAINING_LOG, self.records)

    def on_save_checkpoint(self, checkpoint: dict[str, Any]) -> None:
        """Add the KHAI state (``STATE_KEY``): model, configuration, records, schedule, trainer state."""
        checkpoint[STATE_KEY] = {"version": STATE_VERSION, "model": self.component.model_id,
                                 "config": json.loads(json.dumps(self.component.config, default=str)),
                                 "records": self.records, "optimizer_steps": self.optimizer_steps,
                                 "scheduler": None if self.scheduler is None else self.scheduler.state_dict(),
                                 "trainer": self.component.training_state()}

    def on_load_checkpoint(self, checkpoint: Mapping[str, Any]) -> None:
        """Restore the KHAI state after checking it is this model's and the trainer accepts its configuration."""
        state = checkpoint.get(STATE_KEY)
        if not isinstance(state, Mapping) or state.get("version") != STATE_VERSION:
            raise ValueError(f"Not a KHAI training checkpoint (version {STATE_VERSION})")
        if state["model"] != self.component.model_id:
            raise ValueError(f"The training checkpoint is {state['model']}'s, not {self.component.model_id}'s")
        self.component.check_resume(state["config"])
        if (state["scheduler"] is None) != (self.scheduler is None):
            raise ValueError("Cannot resume: the training checkpoint and this run disagree on an LR scheduler")
        if self.scheduler is not None:
            self.scheduler.load_state_dict(state["scheduler"])
        self.records, self.optimizer_steps = list(state["records"]), state["optimizer_steps"]
        self.component.load_training_state(state["trainer"])


__all__ = ["STATE_KEY", "STATE_VERSION", "KhaiLightningModule"]
