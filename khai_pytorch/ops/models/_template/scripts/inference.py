# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Inferencer: one sample -> the task's prediction.

Usage:
    khai-op inference --pack <this folder> --checkpoint model.pth --data rows.jsonl --images images/ --output out/
"""
from pathlib import Path

import torch

from khai_pytorch.ops.components.inferencer import Inferencer
from khai_pytorch.ops.scripts import inference_cli

PACK = Path(__file__).resolve().parents[1]


class TemplateInferencer(Inferencer):
    """One sample -> the task's prediction: the network's ``forward``, then this model's ``postprocess``."""

    def context(self):
        """``torch.inference_mode()`` around each prediction."""
        return torch.inference_mode()

    def forward(self, inputs):
        """The network's raw outputs for ``inputs`` (the DataModule's sample)."""
        return self.model(inputs)  # TODO: the network's forward pass.

    def postprocess(self, outputs, inputs, row):
        """The task prediction decoded from ``outputs``; the placeholder predicts no target."""
        # TODO: thresholds and decoding into the task format. For segmentation.referring.v1:
        # {"mask": bool array (H, W) at original size or None, "no_target": bool}.
        return {"mask": None, "no_target": True}


def main(argv=None):
    """Command line for ``inference`` (no scoring); writes ``predictions.jsonl`` into ``--output``."""
    inference_cli(PACK, argv)


if __name__ == "__main__":
    main()
