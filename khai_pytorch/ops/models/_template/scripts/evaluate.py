# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Evaluator: shared task scoring (the numbers KHAI reports) plus optional diagnostics.

Usage:
    khai-op evaluate --pack <this folder> --checkpoint model.pth --data annotations.jsonl --images images/ --output out/
"""
from pathlib import Path

from khai_pytorch.ops.components.evaluator import Evaluator
from khai_pytorch.ops.scripts import operation_cli

PACK = Path(__file__).resolve().parents[1]


class TemplateEvaluator(Evaluator):
    """Shared task scoring plus this model's optional diagnostics (``extra_metrics``)."""

    def extra_metrics(self, measurements):
        """Model diagnostics beside the task metric (none yet); they may not redefine it."""
        return {}  # TODO (optional): model diagnostics; never redefine the task metric.


def main(argv=None):
    """Command line for ``evaluate`` (KHAI's shared flow); prints the result."""
    operation_cli(PACK, "evaluate", argv)


if __name__ == "__main__":
    main()
