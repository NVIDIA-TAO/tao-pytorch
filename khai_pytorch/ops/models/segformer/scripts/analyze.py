# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Gap analysis for SegFormer: the semantic task's failures (low IoU, missed, confused, spurious classes) by class.

Usage:
    khai-op analyze --model segformer --checkpoint model.pth --data proxy.jsonl --images images/ --output out/ \
                    --config config.json --values values.json
"""
from pathlib import Path

from khai_pytorch.ops.scripts import operation_cli

PACK = Path(__file__).resolve().parents[1]


def main(argv=None):
    """Command line for ``analyze`` (KHAI's shared flow); prints the result."""
    operation_cli(PACK, "analyze", argv)


if __name__ == "__main__":
    main()
