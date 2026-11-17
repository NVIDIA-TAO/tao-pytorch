# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Evaluate SigLIP2 embeddings with KHAI's shared retrieval scoring (cosine mAP, recall@1/5).

Usage:
    khai-op evaluate --model siglip2-pas --checkpoint model.safetensors --data rows.jsonl --images images/ --output out/
"""
from pathlib import Path

from khai_pytorch.ops.components.evaluator import Evaluator
from khai_pytorch.ops.scripts import operation_cli

PACK = Path(__file__).resolve().parents[1]


class SigLIP2Evaluator(Evaluator):
    """Shared retrieval scoring; no model-specific diagnostics yet."""


def main(argv=None):
    """Command line for ``evaluate`` (KHAI's shared flow); prints the result."""
    operation_cli(PACK, "evaluate", argv)


if __name__ == "__main__":
    main()
