# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""segmentation.instance.v1: the shared evaluation. Every model serving this task is scored by this code (khai_pytorch's).

``score`` measures one sample and ``metrics`` aggregates a dataset. KHAI recomputes the metrics from the
saved measurements with the plan's scoring options, so results stay comparable across models and runs.
"""
from collections.abc import Sequence
from typing import Any

from khai.op.api import Record, Scorer, ScoringContext, binary_mask, task_profile_of

from khai_pytorch.scoring.common import (
    ObjectMatcher,
    detection_metrics,
    mask_crowd_overlap,
    mask_iou,
)

_SCORING = ScoringContext()   # the default scoring context (no options or Job values)

TASK_PROFILE = task_profile_of(__name__)   # khai.core catalog: tasks/segmentation/instance.yaml

# Objects carry their decoded mask under "_mask", so matching decodes every mask once.
MASK_MATCHER = ObjectMatcher(iou=lambda p, t: mask_iou(p["_mask"], t["_mask"]),
                             crowd_overlap=lambda p, t: mask_crowd_overlap(p["_mask"], t["_mask"]),
                             area=lambda t: int(t["_mask"].sum()))


class InstanceSegmentationScorer(Scorer):
    """segmentation.instance.v1: COCO-style instance-mask matching per image, mask mAP over the dataset."""
    def score(self, row: Record, prediction: Record, context: ScoringContext = _SCORING) -> dict[str, Any]:
        """One image's predicted instance masks matched to its annotations under the Job's COCO protocol."""
        root = context.root
        targets = [{**t, "_mask": binary_mask(t["mask"], root)} for t in row["annotations"]]
        instances = [{**p, "_mask": binary_mask(p["mask"], root)} for p in prediction["instances"]]
        return MASK_MATCHER.under(context.resolved.coco()).measure(self.sample_id(row), instances, targets)

    def metrics(self, measurements: Sequence[Record], context: ScoringContext = _SCORING) -> dict[str, float]:
        """``mask_map`` and ``mask_map_50`` under the Job's COCO protocol."""
        return detection_metrics(measurements, "mask", context.resolved.coco())
