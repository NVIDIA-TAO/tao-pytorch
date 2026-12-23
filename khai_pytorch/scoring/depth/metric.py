# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""depth.metric.v1: the shared evaluation. Every model serving this task is scored by this code (khai_pytorch's).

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

TASK_PROFILE = task_profile_of(__name__)   # khai.core catalog: tasks/depth/metric.yaml

DELTA1_RATIO = TASK_PROFILE.protocol_params["delta1_ratio"]   # delta1: share of pixels with max(pred/gt, gt/pred) below this ratio
EPSILON = TASK_PROFILE.protocol_params["epsilon"]   # keeps gt/pred finite; unusable predictions are scored separately


class MetricDepthScorer(Scorer):
    """depth.metric.v1: per-image AbsRel, RMSE and delta1 on the valid pixels, averaged over the dataset."""
    def score(self, row: Record, prediction: Record, context: ScoringContext = _SCORING) -> dict[str, Any]:
        """One image's AbsRel, RMSE and delta1 on its valid pixels; unusable predicted depths count as errors."""
        root, options = context.root, context.options
        target, predicted, invalid = DepthRasters.load(row, prediction["depth"], root).valid_pixels(self.options(options))
        # Unusable predictions are failures, not omissions: relative error 1 and squared error as if predicting 0.
        safe = np.where(invalid, 0.0, predicted)
        error = np.where(invalid, target, np.abs(target - safe))
        ratio = np.where(invalid, np.inf, np.maximum(safe / target, target / np.maximum(safe, EPSILON)))
        return {"sample_id": self.sample_id(row), "valid_pixels": int(target.size), "invalid_fraction": float(invalid.mean()),
                "abs_rel": float((error / target).mean()), "rmse": float(np.sqrt((error ** 2).mean())),
                "delta1": float((ratio < DELTA1_RATIO).mean()), "median_depth": float(np.median(target))}

    def metrics(self, measurements: Sequence[Record], context: ScoringContext = _SCORING) -> dict[str, float]:
        """Each profile metric averaged over the images."""
        return mean_metrics(measurements, self.metric_ids)
