# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Paired SigLIP2/PAS training with AMP, LoRA, DDP, validation and checkpoints on the shared Lightning trainer.

The core ``Trainer`` (``khai_pytorch.ops.lightning``) owns the loop: precision, accumulation, clipping, DDP (torchrun
ranks launched under the Job), epoch-boundary ``resume.ckpt``, Weights & Biases tracking and ``model.pth``. This
trainer adds SigLIP2's optimizer groups and schedule, the contrastive and teacher losses, caption-aware global batches
partitioned across ranks, per-pass seeding, retrieval validation (per epoch and every ``val_check_interval`` optimizer
steps), periodic and top-K weights, and which settings a resumed run may change.
"""
import json
import math
import os
import random
from collections.abc import Callable, Mapping, Sequence
from copy import deepcopy
from pathlib import Path
from typing import Any

import torch
from torch import distributed
from torch.utils.data import DataLoader

from khai_pytorch.ops.components.trainer import Trainer
from khai.op.components.data import read_rows
from khai_pytorch.ops.components.trainer import TrainingJob
from khai_pytorch.ops.lightning.data import process_rank
from khai_pytorch.ops.scripts import operation_cli
from khai_pytorch.ops.models.siglip2.dataloader.experiments import PairDataset, read_pairs
from khai_pytorch.ops.models.siglip2.dataloader.sampling import (
    PairBatchSampler,
    ReproducibleDataset,
)
from khai_pytorch.ops.models.siglip2.model.distributed import (
    batch_weight,
    rank,
    world_size,
)
from khai_pytorch.ops.models.siglip2.model.objective import (
    Features,
    TrainingEncoder,
    contrastive_loss,
    teacher_loss,
)
from khai_pytorch.ops.models.siglip2.scripts.retrieval import evaluate_pairs
from khai_pytorch.ops.models.siglip2.utils.experiment import validate_experiment
from khai_pytorch.ops.models.siglip2.utils.lora import configure_training
from khai_pytorch.ops.models.siglip2.utils.training_state import (
    TrainingCheckpoints,
    TrainingState,
    check_compatible,
    save_weights,
)

PACK = Path(__file__).resolve().parents[1]


class SigLIP2Trainer(Trainer):
    """Train exactly the supplied job rows with explicit experiment settings."""

    network = None
    teacher = None
    loader = None
    validation = None

    def setup(self) -> None:
        """Validate the experiment and prepare trainable towers and an optional frozen teacher."""
        validate_experiment(self.config)
        if self.config["train"]["precision"] == "fp16" and self.pack.device.type != "cuda":
            raise ValueError("fp16 training requires CUDA; choose fp32 or bf16 on CPU")
        self.model.float()
        if self.config["regularization"]["enabled"]:
            self.teacher = TrainingEncoder(deepcopy(self.model).requires_grad_(False).eval())
        configure_training(self.model.inner, self.config)
        self.network = TrainingEncoder(self.model)

    def default_epochs(self) -> int:
        """Read the inherited training epoch count."""
        return self.config["train"]["num_epochs"]

    def batch_size(self) -> int:
        """Image/caption pairs per process."""
        return self.config["dataset"]["train"]["batch_size"]

    def accumulation_steps(self) -> int:
        """Forward passes per optimizer update."""
        return self.config["train"]["accumulation_steps"]

    @property
    def clip_norm(self) -> float | None:
        """Maximum gradient norm (``train.grad_clip_norm``), or None."""
        return self.config["train"]["grad_clip_norm"]

    def precision(self) -> str:
        """``train.precision``: fp32, fp16 (CUDA) or bf16."""
        return str(self.config["train"]["precision"])

    def finite_gradients_required(self) -> bool:
        """Non-finite gradients fail fp32/bf16 runs; fp16 skips such steps through its loss scaler."""
        return self.precision() != "fp16"

    def world_size(self) -> int:
        """One process per configured GPU on every node."""
        return self.config["train"]["num_gpus"] * self.config["train"]["num_nodes"]

    def num_nodes(self) -> int:
        """``train.num_nodes``."""
        return self.config["train"]["num_nodes"]

    def build_optimizer(self) -> torch.optim.Optimizer:
        """Use independent vision/text/logit learning rates, excluding frozen parameters."""
        options, inner = self.config["train"]["optim"], self.model.inner
        groups = []
        for tower in ("vision", "text"):
            parameters = getattr(inner, tower + "_model").named_parameters()
            decay, no_decay = [], []
            for name, parameter in parameters:
                if not parameter.requires_grad:
                    continue
                excluded = parameter.ndim < 2 or any(token in name for token in ("bn", "ln", "bias", "logit_scale"))
                (no_decay if excluded else decay).append(parameter)
            for selected, weight_decay in ((decay, options["weight_decay"]), (no_decay, 0.0)):
                if selected:
                    groups.append({"params": selected, "lr": options[tower + "_lr"], "weight_decay": weight_decay})
        logits = [parameter for parameter in (inner.logit_scale, inner.logit_bias) if parameter.requires_grad]
        if logits:
            groups.append({"params": logits, "lr": options["logit_lr"] or options["text_lr"], "weight_decay": 0.0})
        return torch.optim.AdamW(groups, betas=tuple(options["betas"]), eps=options["eps"])

    def build_scheduler(self, optimizer: Any, total_steps: int) -> Any:
        """Linear warmup followed by cosine, linear or constant learning rate; the optional pulse multiplies it on
        its steps, warmup steps included."""
        options = self.config["train"]["optim"]
        warmup = options["warmup_steps"]

        pulse = options.get("lr_pulse")

        def multiplier(step: int) -> float:
            """Compute a bounded multiplier for one optimizer update."""
            fraction = min(1, (step - warmup) / max(1, total_steps - warmup))
            if step < warmup:
                base = (step + 1) / warmup
            elif options["scheduler"] == "cosine":
                base = (1 + math.cos(math.pi * fraction)) / 2
            else:
                base = 1 - fraction if options["scheduler"] == "linear" else 1
            if pulse and pulse["start_step"] <= step < pulse["start_step"] + pulse["steps"]:
                base *= pulse["factor"]
            return base

        return torch.optim.lr_scheduler.LambdaLR(optimizer, multiplier)

    def training_step(self, sample: Any) -> torch.Tensor:
        """Compute contrastive loss and optional frozen-teacher regularization."""
        features = Features(*self.network(sample.images, sample.texts))
        loss = contrastive_loss(features, sample.metadata, self.config["train"])
        local_loss = self.config["train"]["siglip_loss_dist_impl"] == "local"
        weight = batch_weight(len(features.images), features.images.device) if local_loss or self.teacher is not None else 1.0
        if local_loss:
            loss = loss * weight
        if self.teacher is not None:
            with torch.no_grad():
                target = Features(*self.teacher(sample.images, sample.texts))
            loss = loss + weight * teacher_loss(features, target, self.config["regularization"])
        return loss

    def save_checkpoint(self, path: Path) -> None:
        """Write merged inference weights independently of recovery state."""
        save_weights(self.pack, path)

    def _validation_data(self, job: TrainingJob) -> PairDataset | None:
        """Prefer the DEFT job's validation split over configured standalone sources."""
        if job.validation is not None:
            return PairDataset(read_rows(job.validation["manifest"]), Path(job.validation["images"]))
        sources = self.config["dataset"]["val"]["datasets"]
        return read_pairs(sources) if sources else None

    def train_dataloader(self, job: TrainingJob, epoch: Callable[[], int]) -> DataLoader:
        """Synchronized global caption-aware batches, this rank's part of each; honor loader-worker/pinned-memory
        settings. ``on_epoch_start`` moves the sampler and the per-sample seeds to the running epoch.
        """
        process, processes = process_rank()
        settings = {**self.config["dataset"]["train"], "seed": self.config["dataset"]["seed"],
                    "rank": process, "world_size": processes}
        sampler = PairBatchSampler(job.rows, settings)
        self.pack.data.processor
        dataset = ReproducibleDataset(self.pack.data.training_dataset(job.rows, job.image_root), self.config["dataset"]["seed"])
        self.loader = DataLoader(dataset, batch_sampler=sampler, collate_fn=self.pack.data.collate,
                                 num_workers=settings["num_workers"], pin_memory=self.config["dataset"]["pin_memory"],
                                 generator=torch.Generator().manual_seed(self.config["dataset"]["seed"]))
        return self.loader

    def fit(self, job: TrainingJob) -> Path:
        """Train in this process or as one launched rank (the core trainer launches the ranks); return portable
        weights. cuDNN flags apply for the run and are restored after it.
        """
        if self.world_size() > 1 and "WORLD_SIZE" not in os.environ:
            return super().fit(job)
        if not job.rows:
            raise ValueError("Training requires image/caption pairs")
        options = self.config["train"]
        self.checkpoints = TrainingCheckpoints(self.pack, Path(job.output))
        self.state = TrainingState()
        self.validation = self._validation_data(job)
        if options["checkpointer"]["enable_topk"] and self.validation is None:
            raise ValueError("Top-K checkpointing requires a validation dataset")
        if options["seed"] >= 0:
            torch.manual_seed(options["seed"])
            random.seed(options["seed"])
        cudnn = torch.backends.cudnn
        original = cudnn.benchmark, cudnn.deterministic
        try:
            cudnn.benchmark = options["cudnn"]["benchmark"]
            cudnn.deterministic = options["cudnn"]["deterministic"]
            return super().fit(job)
        finally:
            cudnn.benchmark, cudnn.deterministic = original

    def on_epoch_start(self, epoch: int) -> None:
        """Train active towers (frozen ones stay in evaluation mode) on the epoch's batches and sample seeds."""
        self.state.epoch, self.state.batch = epoch, 0
        self.loader.batch_sampler.epoch = epoch
        self.loader.dataset.epoch = epoch
        self._training_mode()

    def on_batch_start(self, epoch: int, position: int) -> None:
        """Seed each pass by its global position, so a resumed run repeats the same dropout."""
        self.state.batch = position
        seed = self.config["train"]["seed"]
        if seed >= 0:
            torch.manual_seed(seed + (epoch * len(self.loader) + position) * world_size() + rank())

    def on_optimizer_step(self, step: int) -> None:
        """Clamp the logit scale; validate, keep the best and save periodic weights on their step intervals."""
        options = self.config["train"]
        self.state.step, self.state.batch = step, self.state.batch + 1
        with torch.no_grad():
            self.model.inner.logit_scale.clamp_(options["logit_scale_min"], options["logit_scale_max"])
        if self.validation is not None and options["val_check_interval"] and step % options["val_check_interval"] == 0:
            metrics = self._validate(self.validation)
            self._training_mode()
            if rank() == 0:
                self.checkpoints.best(self.state, metrics)
        if options["checkpoint_interval_unit"] == "step" and step % options["checkpoint_interval"] == 0 and rank() == 0:
            self.checkpoints.periodic(self.state)

    def on_epoch_end(self, epoch: int, loss: float) -> dict[str, float]:
        """Validate on the epoch interval; keep the best and save periodic weights on their epoch intervals."""
        options = self.config["train"]
        self.state.epoch, self.state.batch = epoch + 1, 0
        validate = self.validation is not None and (epoch + 1) % options["validation_interval"] == 0
        metrics = self._validate(self.validation) if validate else {}
        if rank() == 0:
            self.checkpoints.best(self.state, metrics)
            if options["checkpoint_interval_unit"] == "epoch" and (epoch + 1) % options["checkpoint_interval"] == 0:
                self.checkpoints.periodic(self.state)
        return metrics

    def training_state(self) -> dict[str, Any]:
        """The optimizer-step count and the kept best checkpoints."""
        return {"step": self.state.step, "best": [[score, name] for score, name in self.state.best]}

    def load_training_state(self, state: Mapping[str, Any]) -> None:
        """Continue the step count and the best-checkpoint ranking of the resumed run."""
        self.state.step = state["step"]
        self.state.best = [(score, name) for score, name in state["best"]]

    def check_resume(self, previous: Mapping[str, Any]) -> None:
        """Resume only under the same model, PEFT, data and training settings (``check_compatible``)."""
        check_compatible(deepcopy(dict(previous)), json.loads(json.dumps(self.config, default=str)))

    def _training_mode(self) -> None:
        """Train active towers while preserving evaluation mode on frozen towers."""
        self.network.train()
        for name in ("vision", "text"):
            tower = getattr(self.model.inner, name + "_model")
            if not any(parameter.requires_grad for parameter in tower.parameters()):
                tower.eval()

    def _validate(self, dataset: PairDataset) -> dict[str, float]:
        """Compute deterministic retrieval metrics on rank zero and share them with all workers."""
        metrics = None
        if rank() == 0:
            options = {**self.config["evaluate"], **self.config["dataset"]["val"]}
            options["pas_ground_truth_mode"] = options["metadata_match_mode"] if options["metadata_match_eval"] else "paired_caption"
            metrics = evaluate_pairs(self.pack, dataset, options)
        if world_size() > 1:
            values = [metrics]
            distributed.broadcast_object_list(values, src=0)
            metrics = values[0]
        return metrics


def main(argv: Sequence[str] | None = None) -> None:
    """Run paired training through the shared KHAI operation CLI."""
    operation_cli(PACK, "train", argv)


if __name__ == "__main__":
    main()
