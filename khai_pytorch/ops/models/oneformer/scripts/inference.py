# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""OneFormer inference: one image -> a class-id mask at the original resolution (semantic task).

Usage:
    khai-op inference --model oneformer --checkpoint model.pth --data rows.jsonl --images images/ --output out/ --config config.json
"""
from pathlib import Path

import torch
import torch.nn.functional as F

from khai_pytorch.ops.components.inferencer import Inferencer
from khai_pytorch.ops.models.oneformer.model import class_ids, semantic_inference
from khai_pytorch.ops.scripts import inference_cli

PACK = Path(__file__).resolve().parents[1]


class OneFormerInferencer(Inferencer):
    """One image -> a class-id mask at the original resolution (semantic task)."""

    def context(self):
        """``torch.inference_mode()`` around each prediction."""
        return torch.inference_mode()

    def forward(self, inputs):
        """The network's class and mask logits for the image and its task tokens, as a batch of one."""
        image = inputs["image"][None].to(self.pack.device)
        return self.model(image, inputs["task"][None].to(self.pack.device))

    def postprocess(self, outputs, inputs, row):
        """``{"mask": ...}``: class ids at the original size from the semantic scores of the unpadded masks."""
        # Original OneFormer order: mask logits -> padded input size -> crop the padding -> original size,
        # then class probabilities (without no-object) x mask probabilities, argmax.
        padded = inputs["image"].shape[-2:]
        height, width = inputs["resized_size"]
        masks = F.interpolate(outputs["pred_masks"], size=padded, mode="bilinear", align_corners=False)
        masks = F.interpolate(masks[:, :, :height, :width], size=inputs["original_size"], mode="bilinear", align_corners=False)
        scores = semantic_inference(outputs["pred_logits"][0], masks[0])
        indices = scores.argmax(0).cpu().numpy()
        return {"mask": torch.tensor(class_ids(self.config))[indices].numpy()}


def main(argv=None):
    """Command line for ``inference`` (no scoring); writes ``predictions.jsonl`` into ``--output``."""
    inference_cli(PACK, argv)


if __name__ == "__main__":
    main()
