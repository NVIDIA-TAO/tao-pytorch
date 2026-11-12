# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Gap analysis for Mask Grounding DINO: per-expression hardness and ranked failures on a proxy set.

    khai-op analyze --model mask-grounding-dino --checkpoint model.pth --data proxy.jsonl --images images/ \
                    --output out/ --values values.json [--minimum-iou 0.5]

Failure kinds and slices come from the shared referring task: false presence, false absence and low
mask IoU, grouped by target presence and expression length.
"""
from pathlib import Path

from khai_pytorch.ops.scripts import operation_cli

PACK = Path(__file__).resolve().parents[1]


def main(argv=None):
    """Command line for ``analyze`` (KHAI's shared flow); prints the result."""
    operation_cli(PACK, "analyze", argv)


if __name__ == "__main__":
    main()
