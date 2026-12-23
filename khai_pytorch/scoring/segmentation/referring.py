# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""segmentation.referring.v1: the shared evaluation. Every model serving this task is scored by this code (khai_pytorch's).

``score`` measures one sample and ``metrics`` aggregates a dataset. KHAI recomputes the metrics from the
saved measurements with the plan's scoring options, so results stay comparable across models and runs.
"""
from collections.abc import Sequence
from typing import Any

import numpy as np
from khai.op.api import (
    Record,
    Scorer,
    ScoringContext,
    task_profile_of,
)
from khai.op.api import (
    expression_identity as identity,
)
from khai.op.api import (
    predicts_no_target as _predicts_no_target,
)
from khai.op.api import (
    regions_union as ground_truth,
)

_SCORING = ScoringContext()   # the default scoring context (no options or Job values)

TASK_PROFILE = task_profile_of(__name__)   # khai.core catalog: tasks/segmentation/referring.yaml
METRIC = TASK_PROFILE.primary_metric.id


class ReferringSegmentationScorer(Scorer):
    """segmentation.referring.v1: per-expression mask IoU (no-target decisions included), averaged over the dataset."""
    def score(self, row: Record, prediction: Record, context: ScoringContext = _SCORING) -> dict[str, Any]:
        """Identities, no-target decisions, intersection/union counts and IoU for one expression."""
        ground = ground_truth(row)
        ground_empty, predicted_empty = ground is None, _predicts_no_target(prediction)
        if ground_empty or predicted_empty:
            intersection = union = 0
            iou = float(ground_empty and predicted_empty)
        else:
            mask = np.asarray(prediction["mask"], dtype=bool)
            if mask.shape != ground.shape:
                raise ValueError("Predicted mask resolution differs from the annotation")
            intersection, union = int((ground & mask).sum()), int((ground | mask).sum())
            iou = intersection / union if union else 0.0
        image, expression, sentence = identity(row)
        return {"img_id": image, "expr_id": expression, "sent_id": sentence,
                "gt_nt": ground_empty, "pred_nt": predicted_empty, "I": intersection, "U": union, "cIoU": iou}

    def metrics(self, measurements: Sequence[Record], context: ScoringContext = _SCORING) -> dict[str, float]:
        """The primary metric: the mean per-expression IoU (an empty dataset is refused)."""
        if not measurements:
            raise ValueError("Cannot score an empty dataset")
        return {METRIC: sum(m["cIoU"] for m in measurements) / len(measurements)}
