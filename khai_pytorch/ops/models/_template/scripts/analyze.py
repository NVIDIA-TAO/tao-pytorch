# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Run gap analysis for this pack on a proxy set: per-sample hardness and ranked failures.

The pack inherits its task's analyzer (``khai_data_services.ops.tasks.<category>.<name>``); it defines the failure
kinds and slices. To add model-aware signals, set ``gap_analyzer_class`` to a subclass that overrides
``slices(sample)`` or ``observations(sample, options)`` and extends the ``super()`` result, and list a new
failure kind in ``failure_kinds``.

Usage:
    khai-op analyze --pack <this folder> --checkpoint model.pth --data proxy.jsonl --images images/ --output out/ \
                    --values values.json
"""
from pathlib import Path

from khai_pytorch.ops.scripts import operation_cli

PACK = Path(__file__).resolve().parents[1]


def main(argv=None):
    """Command line for ``analyze`` (KHAI's shared flow); prints the result."""
    operation_cli(PACK, "analyze", argv)


if __name__ == "__main__":
    main()
