# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Trainer: how a PyTorch pack fine-tunes; the shared loop is PyTorch Lightning (``khai_pytorch.ops.lightning``).

``fit`` runs every pack under the same rules KHAI records (epochs, the seeded sample order, gradient accumulation
with an exact last group, clipping, non-finite guards, precision, progress lines and cancel, ``training.json``,
epoch-boundary ``resume.ckpt``, experiment tracking, the ``model.pth`` checkpoint). Subclasses implement:

- ``build_optimizer()``             the optimizer over ``self.model``'s parameters
- ``training_step(sample) -> loss`` one forward pass's scalar loss tensor (``sample`` from the DataModule)
- ``save_checkpoint(path)``         write the trained weights

and may override ``setup()``, ``default_epochs()``, ``batch_size()`` (samples per forward pass, collated by the
DataModule), ``accumulation_steps()`` (batches per optimizer step), ``build_scheduler(optimizer, total_steps)``
(stepped after every optimizer step), ``precision()``, ``train_dataloader(job, epoch)``, the per-step hooks
(``on_epoch_start``, ``on_batch_start``, ``on_optimizer_step``, ``on_epoch_end`` returning validation metrics),
the resume hooks (``training_state``, ``load_training_state``, ``check_resume``), the process layout
(``world_size``, ``num_nodes``, ``find_unused_parameters``) and the class attributes below.

A run of ``world_size() > 1`` processes outside a launcher starts them with torchrun under this process
(``khai_pytorch.ops.lightning.launch``), which stays the Job's only progress writer.
"""
from collections.abc import Callable, Iterable, Mapping, Sequence
from dataclasses import dataclass
import os
from pathlib import Path
import random
from typing import Any

from khai.core.cv.loading import load
from khai.core.cv.schema.packs import OutputFile
from khai.core.cv.vocab import Operation
from khai.op.components.base import Component, UnsupportedOperation

TRAINING_LOG = OutputFile.TRAINING_LOG.value
TRAIN_PHASE = Operation.TRAIN.value   # the progress phase of the training loop


@dataclass(frozen=True)
class TrainingJob:
    """What to train on: the rows, the image root they are relative to, the output directory for the checkpoint, the
    epochs (``None``: the trainer's default) and the job's validation set.
    """

    rows: Sequence[Mapping[str, Any]]
    image_root: str | Path
    output: str | Path
    epochs: int | None = None
    validation: Mapping[str, Any] | None = None


class Trainer(Component):
    """The shared fine-tuning loop; subclasses implement ``build_optimizer``, ``training_step`` and
    ``save_checkpoint``.
    """

    clip_norm = None            # Max gradient norm, or None for no clipping.
    shuffle = False             # Visit samples in a seeded random order each epoch.
    checkpoint_name = OutputFile.CHECKPOINT.value

    def setup(self) -> None:
        """Build losses/matchers and set trainable parameters before the optimizer is created."""

    def default_epochs(self) -> int:
        """Epochs when the job requests none: the pack config's ``epochs`` (1 when unset)."""
        return int(self.config.get("epochs", 1))

    def batch_size(self) -> int:
        """Samples per forward pass; 1 passes single samples (no collation) to ``training_step``."""
        return 1

    def accumulation_steps(self) -> int:
        """Forward passes per optimizer step."""
        return 1

    def build_scheduler(self, optimizer: Any, total_steps: int) -> Any:
        """An LR scheduler stepped after each optimizer step, or None."""
        return None

    def parameters(self) -> Iterable[Any]:
        """The trained parameters (for ``build_optimizer``); clipping covers every parameter with a gradient."""
        return self.model.parameters()

    def build_optimizer(self) -> Any:
        """The optimizer over the trainable parameters."""
        raise UnsupportedOperation(f"{self.model_id} does not implement Trainer.build_optimizer")

    def training_step(self, sample: Any) -> Any:
        """The scalar loss tensor of one forward pass: ``sample`` is one sample, or a collated batch when
        ``batch_size() > 1``.
        """
        raise UnsupportedOperation(f"{self.model_id} does not implement Trainer.training_step")

    def save_checkpoint(self, path: Path) -> None:
        """Write the trained weights to ``path``."""
        raise UnsupportedOperation(f"{self.model_id} does not implement Trainer.save_checkpoint")

    def on_epoch_start(self, epoch: int) -> None:
        """Called before each epoch; puts the model in training mode."""
        if hasattr(self.model, "train"):
            self.model.train()

    def order(self, count: int, epoch: int) -> list[int]:
        """The sample order of one epoch: as given, or a shuffle seeded by the config's ``seed`` and the epoch."""
        indices = list(range(count))
        if self.shuffle:
            random.Random(self.config.get("seed", 0) + epoch).shuffle(indices)
        return indices

    def precision(self) -> str:
        """Training precision: ``fp32`` (default), ``fp16`` or ``bf16`` (mixed precision on the model's device)."""
        return "fp32"

    def world_size(self) -> int:
        """Processes one training run uses (one per device); more than one runs under torchrun."""
        return 1

    def num_nodes(self) -> int:
        """Nodes those processes span."""
        return 1

    def find_unused_parameters(self) -> bool:
        """Whether DDP must tolerate parameters that get no gradient in a step."""
        return False

    def finite_gradients_required(self) -> bool:
        """Refuse a step whose (unscaled) gradients are not finite (fp16 runs skip such steps instead)."""
        return False

    def train_dataloader(self, job: TrainingJob, epoch: Callable[[], int]) -> Any:
        """The training batches: ``batch_size()`` samples of the DataModule's training dataset in ``order`` of the
        running ``epoch()``, this rank's share.
        """
        training_loader = load("khai_pytorch.ops.lightning.data:training_loader")
        return training_loader(self.pack.data.training_dataset(job.rows, job.image_root), self.batch_size(), self.order,
                               epoch, self.pack.data.collate)

    def on_batch_start(self, epoch: int, position: int) -> None:
        """Called before the forward pass at ``position`` of ``epoch`` (0-based)."""

    def on_optimizer_step(self, step: int) -> None:
        """Called after optimizer step ``step`` (1-based, steps an fp16 overflow skipped excluded)."""

    def on_epoch_end(self, epoch: int, loss: float) -> Mapping[str, float] | None:
        """Called after epoch ``epoch`` (0-based) with its mean sample loss; returns metrics to record (e.g.
        validation), or None.
        """
        return None

    def training_state(self) -> dict[str, Any]:
        """Trainer state ``resume.ckpt`` keeps beyond the model, optimizer and schedule (plain values only)."""
        return {}

    def load_training_state(self, state: Mapping[str, Any]) -> None:
        """Restore ``training_state`` from a resumed checkpoint."""

    def check_resume(self, previous: Mapping[str, Any]) -> None:
        """Raise ValueError unless a run configured as ``previous`` may continue under this configuration."""

    def fit(self, job: TrainingJob) -> Path:
        """Train on exactly ``job.rows``; return the checkpoint path inside ``job.output``, where ``training.json``
        (the per-epoch records) and ``resume.ckpt`` are written too.

        ``job.validation`` (the job's validation set) is for trainers whose ``on_epoch_end`` validates.
        """
        if self.world_size() > 1 and "WORLD_SIZE" not in os.environ:
            return load("khai_pytorch.ops.lightning.launch:launch")(self.pack, job, self.progress)
        return load("khai_pytorch.ops.lightning.training:fit")(self, job)
