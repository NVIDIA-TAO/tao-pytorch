# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Gap analysis for SigLIP2: retrieval failures (wrong nearest neighbour, low AP) by identity and confused identity.

Usage:
    khai-op analyze --model siglip2-pas --checkpoint model.safetensors --data rows.jsonl --images images/ \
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
