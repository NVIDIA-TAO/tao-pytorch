# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""depth.relative.v1: the shared evaluation. Every model serving this task is scored by this code (khai_pytorch's).

``score`` measures one sample and ``metrics`` aggregates a dataset. KHAI recomputes the metrics from the
saved measurements with the plan's scoring options, so results stay comparable across models and runs.
"""
from collections.abc import Sequence
from typing import Any

import numpy as np
from khai.op.api import Record, Scorer, ScoringContext, task_profile_of

from khai_pytorch.scoring.common import mean_metrics
from khai_pytorch.scoring.depth.common import DepthRasters

_SCORING = ScoringContext()   # the default scoring context (no options or Job values)

TASK_PROFILE = task_profile_of(__name__)   # khai.core catalog: tasks/depth/relative.yaml
DELTA1_RATIO = TASK_PROFILE.protocol_params["delta1_ratio"]


def _align(target: np.ndarray, predicted: np.ndarray) -> tuple[float, float, np.ndarray] | None:
    """Least-squares scale and shift of the predicted inverse depth onto the target's, and the aligned depth.

    None when the prediction cannot be aligned: a constant prediction, or an alignment with non-positive depth.
    """
    matrix = np.column_stack([1 / predicted, np.ones(len(predicted))])
    if np.linalg.matrix_rank(matrix) != 2:
        return None
    scale, shift = np.linalg.lstsq(matrix, 1 / target, rcond=None)[0]
    inverse = matrix @ [scale, shift]
    if np.any(inverse <= 0):
        return None
    return float(scale), float(shift), 1 / inverse


class RelativeDepthScorer(Scorer):
    """depth.relative.v1: depth errors after a least-squares scale and shift of the predicted inverse depth."""
    def score(self, row: Record, prediction: Record, context: ScoringContext = _SCORING) -> dict[str, Any]:
        """One image's aligned AbsRel and delta1 and the alignment; a prediction with unusable pixels or that cannot be
        aligned scores as a failure.
        """
        root, options = context.root, context.options
        target, predicted, invalid = DepthRasters.load(row, prediction["depth"], root).valid_pixels(self.options(options))
        result = {"sample_id": self.sample_id(row), "valid_pixels": int(target.size), "invalid_fraction": float(invalid.mean()),
                  "median_depth": float(np.median(target))}
        alignment = None if invalid.any() else _align(target, predicted)
        if alignment is None:
            return {**result, "aligned_abs_rel": 1.0, "aligned_delta1": 0.0, "alignment_failed": True}
        scale, shift, aligned = alignment
        return {**result, "aligned_abs_rel": float((np.abs(target - aligned) / target).mean()),
                "aligned_delta1": float((np.maximum(aligned / target, target / aligned) < DELTA1_RATIO).mean()),
                "scale": scale, "shift": shift, "alignment_failed": False}

    def metrics(self, measurements: Sequence[Record], context: ScoringContext = _SCORING) -> dict[str, float]:
        """Each profile metric averaged over the images."""
        return mean_metrics(measurements, self.metric_ids)
