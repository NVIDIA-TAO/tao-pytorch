# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""detection.boxes.v1: the shared evaluation. Every model serving this task is scored by this code (khai_pytorch's).

``score`` measures one sample and ``metrics`` aggregates a dataset. KHAI recomputes the metrics from the
saved measurements with the plan's scoring options, so results stay comparable across models and runs.
"""
from collections.abc import Sequence
from typing import Any

from khai.op.api import Record, Scorer, ScoringContext, task_profile_of

from khai_pytorch.scoring.common import SIZED_BOX_MATCHER, detection_metrics

_SCORING = ScoringContext()   # the default scoring context (no options or Job values)

TASK_PROFILE = task_profile_of(__name__)   # khai.core catalog: tasks/detection/boxes.yaml


class BoxDetectionScorer(Scorer):
    """detection.boxes.v1: COCO-style box matching per image, box mAP over the dataset."""
    def score(self, row: Record, prediction: Record, context: ScoringContext = _SCORING) -> dict[str, Any]:
        """One image's predicted boxes matched to its annotations under the Job's COCO protocol."""
        matcher = SIZED_BOX_MATCHER.under(context.resolved.coco())
        return matcher.measure(self.sample_id(row), prediction["boxes"], row["annotations"])

    def metrics(self, measurements: Sequence[Record], context: ScoringContext = _SCORING) -> dict[str, float]:
        """``bbox_map`` and ``bbox_map_50`` under the Job's COCO protocol."""
        return detection_metrics(measurements, "bbox", context.resolved.coco())
