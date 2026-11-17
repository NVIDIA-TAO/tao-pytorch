# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""SigLIP2/PAS image/text inference components and the shared command line.

Usage:
    khai-op inference --model siglip2-pas --checkpoint model.safetensors --data rows.jsonl --images images/ --output out/
"""
from collections.abc import Mapping, Sequence
from contextlib import AbstractContextManager
from pathlib import Path
from typing import Any

import torch

from khai_pytorch.ops.components.inferencer import Inferencer
from khai_pytorch.ops.scripts import inference_cli
from khai_pytorch.ops.models.siglip2.utils.tensors import TensorInputs

PACK = Path(__file__).resolve().parents[1]


class SigLIP2Inferencer(Inferencer):
    """One image or text query to its normalized embedding."""

    def context(self) -> AbstractContextManager:
        """``torch.inference_mode()`` around each prediction."""
        return torch.inference_mode()

    def forward(self, inputs: TensorInputs) -> torch.Tensor:
        """The pooled embedding of the processor outputs, pixel values in the weights' dtype."""
        return self.model.encode_image(inputs) if "pixel_values" in inputs else self.model.encode_text(inputs)

    def postprocess(self, outputs: torch.Tensor, inputs: TensorInputs, row: Mapping[str, Any]) -> dict[str, Any]:
        """``{"embedding": ...}``: the pooled embedding as a float32 NumPy vector."""
        return {"embedding": outputs[0].float().cpu().numpy()}


def main(argv: Sequence[str] | None = None) -> None:
    """Command line for ``inference`` (no scoring); writes ``predictions.jsonl`` into ``--output``."""
    inference_cli(PACK, argv)


if __name__ == "__main__":
    main()
