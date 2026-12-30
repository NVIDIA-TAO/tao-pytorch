# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Gap analysis for stereo depth: high end-point error, outlier pixels and invalid disparities, by disparity range.

Usage:
    khai-op analyze --model foundation-stereo --checkpoint model.pth --data rows.jsonl --images images/ \\
                    --output out/ --values values.json
"""
from pathlib import Path

from khai_pytorch.ops.scripts import operation_cli

PACK = Path(__file__).resolve().parents[1]


def main(argv=None):
    """Command line for ``analyze`` (KHAI's shared flow); prints the result."""
    operation_cli(PACK, "analyze", argv)


if __name__ == "__main__":
    main()
