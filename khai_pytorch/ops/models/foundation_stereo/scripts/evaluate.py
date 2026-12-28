# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Evaluate stereo disparity with KHAI's shared scoring (EPE, D1, bad-1px and bad-3px over the valid pixels).

Usage:
    khai-op evaluate --model foundation-stereo --checkpoint model.pth --data rows.jsonl --images images/ --output out/
"""
from pathlib import Path

from khai_pytorch.ops.components.evaluator import Evaluator
from khai_pytorch.ops.scripts import operation_cli

PACK = Path(__file__).resolve().parents[1]


class FoundationStereoEvaluator(Evaluator):
    """Shared stereo scoring; no model-specific diagnostics yet."""


def main(argv=None):
    """Command line for ``evaluate`` (KHAI's shared flow); prints the result."""
    operation_cli(PACK, "evaluate", argv)


if __name__ == "__main__":
    main()
