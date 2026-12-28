# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""FoundationStereo and Fast FoundationStereo disparity inference and the shared command line.

Usage:
    khai-op inference --model foundation-stereo --checkpoint model.pth --data rows.jsonl --images images/ --output out/
"""
from collections.abc import Mapping, Sequence
from contextlib import AbstractContextManager
from pathlib import Path
from typing import Any

import torch

from khai_pytorch.ops.components.inferencer import Inferencer
from khai_pytorch.ops.models.foundation_stereo.model.foundation_stereo.utils import InputPadder
from khai_pytorch.ops.models.foundation_stereo.utils.experiment import PAD_DIVISOR, refinement_iterations
from khai_pytorch.ops.scripts import inference_cli

PACK = Path(__file__).resolve().parents[1]


class FoundationStereoInferencer(Inferencer):
    """One stereo pair to its disparity map (pixels of the left image)."""

    def context(self) -> AbstractContextManager:
        """``torch.inference_mode()`` around each prediction."""
        return torch.inference_mode()

    def forward(self, inputs: Mapping[str, torch.Tensor]) -> torch.Tensor:
        """The disparity (1, 1, H, W): the pair padded to multiples of 32, refined for ``inference.iters`` GRU
        iterations (default ``model.valid_iters``) and cropped back.
        """
        left, right = (inputs[side].to(self.pack.device) for side in ("left", "right"))
        padder = InputPadder(left.shape, divis_by=PAD_DIVISOR)
        left, right = padder.pad(left, right)
        disparity = self.model(left, right, iters=refinement_iterations(self.config), test_mode=True)
        return padder.unpad(disparity.float())

    def postprocess(self, outputs: torch.Tensor, inputs: Mapping[str, torch.Tensor], row: Mapping[str, Any]) -> dict[str, Any]:
        """``{"disparity": ...}``: the (H, W) float32 NumPy disparity in pixels."""
        return {"disparity": outputs[0, 0].cpu().numpy()}


def main(argv: Sequence[str] | None = None) -> None:
    """Command line for ``inference`` (no scoring); writes ``predictions.jsonl`` into ``--output``."""
    inference_cli(PACK, argv)


if __name__ == "__main__":
    main()
