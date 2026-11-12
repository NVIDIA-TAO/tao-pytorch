# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Trainer: this model's optimizer, per-sample loss and checkpoint format; the core owns the loop (PyTorch Lightning:
precision, accumulation, clipping, resume.ckpt, tracking; see khai_pytorch.ops.lightning).

Usage:
    khai-op train --pack <this folder> --checkpoint model.pth --data annotations.jsonl --images images/ --output out/ [--epochs N]
"""
from pathlib import Path

import torch

from khai_pytorch.ops.components.trainer import Trainer
from khai_pytorch.ops.scripts import operation_cli

PACK = Path(__file__).resolve().parents[1]


class TemplateTrainer(Trainer):
    """This model's optimizer, per-sample loss and checkpoint format; the core Trainer owns the loop."""

    clip_norm = None  # TODO: e.g. 0.1

    def accumulation_steps(self):
        """Forward passes per optimizer step: the config's ``batch_size`` (1 when unset)."""
        return int(self.config.get("batch_size", 1))

    def build_optimizer(self):
        """SGD over every parameter at the config's ``learning_rate`` (0.01 when unset)."""
        return torch.optim.SGD(self.model.parameters(), lr=float(self.config.get("learning_rate", 0.01)))

    def training_step(self, sample):
        """One sample's scalar training loss; the placeholder is a squared error against 1."""
        # TODO: forward with targets and return the scalar training loss for one sample.
        return (self.model(sample) - 1.0).pow(2).sum()

    def save_checkpoint(self, path):
        """Write the model's state dict to ``path``."""
        torch.save(self.model.state_dict(), path)


def main(argv=None):
    """Command line for ``train`` (KHAI's shared flow); prints the result."""
    operation_cli(PACK, "train", argv)


if __name__ == "__main__":
    main()
