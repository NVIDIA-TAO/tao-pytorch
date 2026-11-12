# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""DINOv3 inference: one image -> its CLS embedding (``embedding.retrieval.v1`` prediction).

Usage:
    khai-op inference --model dinov3 --checkpoint model.safetensors --data rows.jsonl --images images/ --output out/
"""
from pathlib import Path

import torch

from khai_pytorch.ops.components.inferencer import Inferencer
from khai_pytorch.ops.scripts import inference_cli

PACK = Path(__file__).resolve().parents[1]


class DINOv3Inferencer(Inferencer):
    """One image -> its CLS embedding (``embedding.retrieval.v1`` prediction)."""

    def context(self):
        """``torch.inference_mode()`` around each prediction."""
        return torch.inference_mode()

    def forward(self, inputs):
        """The CLS embedding of the image as a batch of one, in the weights' dtype."""
        dtype = next(self.model.parameters()).dtype
        return self.model(inputs["image"].unsqueeze(0).to(self.pack.device, dtype))

    def postprocess(self, outputs, inputs, row):
        """``{"embedding": ...}``: the CLS embedding as a float32 NumPy vector."""
        return {"embedding": outputs[0].float().cpu().numpy()}


def main(argv=None):
    """Command line for ``inference`` (no scoring); writes ``predictions.jsonl`` into ``--output``."""
    inference_cli(PACK, argv)


if __name__ == "__main__":
    main()
