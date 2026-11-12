# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""SegFormer inference: one image -> a class-id mask at the original resolution.

Usage:
    khai-op inference --model segformer --checkpoint model.pth --data rows.jsonl --images images/ --output out/ --config config.json
"""
from pathlib import Path

import torch
import torch.nn.functional as F

from khai_pytorch.ops.components.inferencer import Inferencer
from khai_pytorch.ops.models.segformer.model import class_ids
from khai_pytorch.ops.scripts import inference_cli

PACK = Path(__file__).resolve().parents[1]


class SegFormerInferencer(Inferencer):
    """One image -> a class-id mask at the original resolution."""

    def context(self):
        """``torch.inference_mode()`` around each prediction."""
        return torch.inference_mode()

    def forward(self, inputs):
        """The segmentation logits of the image as a batch of one."""
        return self.model(inputs["image"][None].to(self.pack.device))

    def postprocess(self, outputs, inputs, row):
        """``{"mask": ...}``: class ids at the original size from the argmax of the resized logits."""
        # Logits go straight to the original size (TAO resizes to the squashed input and leaves the rest to the caller).
        logits = F.interpolate(outputs, size=inputs["original_size"], mode="bilinear", align_corners=False)
        indices = logits.argmax(1)[0].cpu().numpy()
        return {"mask": torch.tensor(class_ids(self.config))[indices].numpy()}


def main(argv=None):
    """Command line for ``inference`` (no scoring); writes ``predictions.jsonl`` into ``--output``."""
    inference_cli(PACK, argv)


if __name__ == "__main__":
    main()
