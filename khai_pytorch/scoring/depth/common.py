# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""The depth scorers' shared raster reader: one sample's aligned target/predicted rasters and valid mask."""
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
from khai.op.api import Record, load_array


@dataclass(frozen=True)
class DepthRasters:
    """One sample's aligned target and predicted rasters, and its optional binary valid mask."""

    target: np.ndarray
    predicted: np.ndarray
    valid_mask: np.ndarray | None = None

    @classmethod
    def load(cls, row: Record, predicted: Any, root: str | Path | None) -> "DepthRasters":
        """The row's ``target`` (and ``valid_mask``) and the ``predicted`` raster, checked to be aligned 2-D rasters."""
        target = load_array(row["target"], root, float)
        predicted = load_array(predicted, root, float)
        if target.shape != predicted.shape or target.ndim != 2:
            raise ValueError("Depth target and prediction must be equal-size 2-D rasters")
        if "valid_mask" not in row:
            return cls(target, predicted)
        mask = load_array(row["valid_mask"], root)
        if mask.shape != target.shape or not np.isin(mask, [0, 1]).all():
            raise ValueError("valid_mask must be a binary raster aligned with the target")
        return cls(target, predicted, mask.astype(bool))

    def valid_pixels(self, options: Mapping[str, Any]) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Target and prediction on the valid pixels inside the evaluation range, and which predictions are
        unusable (non-finite or <= 0).
        """
        valid = np.isfinite(self.target) & (self.target > options["min_value"])
        if options.get("max_value") is not None:
            valid &= self.target <= options["max_value"]
        if self.valid_mask is not None:
            valid &= self.valid_mask
        if not valid.any():
            raise ValueError("Depth samples need valid pixels inside the evaluation range")
        target, predicted = self.target[valid], self.predicted[valid]
        return target, predicted, ~np.isfinite(predicted) | (predicted <= 0)
