# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""depth.stereo.v1: the shared evaluation. Every model serving this task is scored by this code (khai_pytorch's).

``score`` measures one sample and ``metrics`` aggregates a dataset. KHAI recomputes the metrics from the
saved measurements with the plan's scoring options, so results stay comparable across models and runs.
"""
from collections.abc import Sequence
from typing import Any

import numpy as np
from khai.op.api import Record, Scorer, ScoringContext, task_profile_of

from khai_pytorch.scoring.depth.common import DepthRasters

_SCORING = ScoringContext()   # the default scoring context (no options or Job values)

TASK_PROFILE = task_profile_of(__name__)   # khai.core catalog: tasks/depth/stereo.yaml
D1_ERROR_PIXELS = TASK_PROFILE.protocol_params["d1_error_pixels"]   # a D1 outlier's error exceeds this many pixels ...
D1_RELATIVE_ERROR = TASK_PROFILE.protocol_params["d1_relative_error"]   # ... and this share of the true disparity

BAD_PIXEL_ERRORS = TASK_PROFILE.protocol_params["bad_pixel_errors"]   # metric id -> end-point error in pixels above which a pixel is bad


class StereoDepthScorer(Scorer):
    """depth.stereo.v1: disparity end-point error, D1 outliers and bad pixels, over every valid pixel of the dataset."""
    def score(self, row: Record, prediction: Record, context: ScoringContext = _SCORING) -> dict[str, Any]:
        """One image pair's summed end-point error and its D1 and bad-pixel counts; unusable disparities take the
        ``invalid_error`` penalty and count as outliers.
        """
        root, options = context.root, context.options
        options = self.options(options)
        target, predicted, invalid = DepthRasters.load(row, prediction["disparity"], root).valid_pixels(options)
        # Unusable disparities are outliers with a pinned penalty, never silently dropped.
        error = np.where(invalid, options["invalid_error"], np.abs(target - np.where(invalid, 0, predicted)))
        outliers = invalid | ((error > D1_ERROR_PIXELS) & (error / target > D1_RELATIVE_ERROR))
        return {"sample_id": self.sample_id(row), "valid_pixels": int(target.size), "invalid_count": int(invalid.sum()),
                "epe_sum": float(error.sum()), "d1_count": int(outliers.sum()),
                **{f"{name}_count": int((invalid | (error > limit)).sum()) for name, limit in BAD_PIXEL_ERRORS.items()},
                "median_disparity": float(np.median(target))}

    def metrics(self, measurements: Sequence[Record], context: ScoringContext = _SCORING) -> dict[str, float]:
        """``epe``, ``d1`` and each bad-pixel metric over all valid pixels of the dataset (pixel-weighted)."""
        pixels = sum(m["valid_pixels"] for m in measurements)
        return {"epe": sum(m["epe_sum"] for m in measurements) / pixels,
                "d1": sum(m["d1_count"] for m in measurements) / pixels,
                **{name: sum(m[f"{name}_count"] for m in measurements) / pixels for name in BAD_PIXEL_ERRORS}}
