# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Evaluate Mask Grounding DINO with KHAI's shared referring-segmentation scoring.

    khai-op evaluate --model mask-grounding-dino --checkpoint model.pth --data annotations.jsonl --images images/ --output out/

Reports the task metric ``mean_expression_iou`` (protocol ``khai-mgd-expression-iou.v1``)
plus target-presence accuracies as diagnostics, and writes per-expression measurements.
"""
from pathlib import Path

from khai_pytorch.ops.components.evaluator import Evaluator
from khai_pytorch.ops.scripts import operation_cli

PACK = Path(__file__).resolve().parents[1]


class MgdEvaluator(Evaluator):
    """Shared referring scoring plus target-presence accuracies as diagnostics."""

    def extra_metrics(self, measurements):
        """How often the no-target head decides presence correctly (TAO's T_acc / N_acc)."""
        present = [m for m in measurements if not m['gt_nt']]
        absent = [m for m in measurements if m['gt_nt']]
        values = {}
        if present:
            values['target_presence_accuracy'] = sum(not m['pred_nt'] for m in present) / len(present)
        if absent:
            values['no_target_accuracy'] = sum(m['pred_nt'] for m in absent) / len(absent)
        return values


def main(argv=None):
    """Command line for ``evaluate`` (KHAI's shared flow); prints the result."""
    operation_cli(PACK, "evaluate", argv)


if __name__ == '__main__':
    main()
