# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Evaluate SegFormer with KHAI's shared semantic scoring (dataset mIoU, pixel accuracy).

Usage:
    khai-op evaluate --model segformer --checkpoint model.pth --data annotations.jsonl --images images/ --output out/ --config config.json
"""
from pathlib import Path

from khai_pytorch.ops.components.evaluator import Evaluator
from khai_pytorch.ops.scripts import operation_cli

PACK = Path(__file__).resolve().parents[1]


class SegFormerEvaluator(Evaluator):
    """Shared semantic scoring; no model-specific diagnostics yet."""


def main(argv=None):
    """Command line for ``evaluate`` (KHAI's shared flow); prints the result."""
    operation_cli(PACK, "evaluate", argv)


if __name__ == "__main__":
    main()
