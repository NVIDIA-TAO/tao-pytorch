# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""FoundationPose registration, tracking and measured-geometry correction settings."""
from typing import Literal

from khai.core.cv.schema.common import Document, Object, Positive
from pydantic import Field


class FoundationPoseInferenceConfig(Document):
    """Estimate each pose independently, or track explicitly identified instances through a sequence."""

    mode: Literal["register", "track"] = Field(default="register", description="Independent frames or ordered tracks.")
    policy: Literal["fixed", "v1"] = Field(default="fixed", description="Apply measured-geometry fixes or report stock v1.")
    symmetry: Literal["none", "bop", "auto", "cad"] = Field(
        default="bop", description="Fixed policy symmetry source. A row may supply a precomputed card_file."
    )
    registration_iterations: Positive = Field(default=5, description="Refiner iterations per registration candidate.")
    tracking_iterations: Positive = Field(default=3, description="Refiner iterations from the previous pose.")
    chunk_size: Positive = Field(default=16, description="Maximum pose crops per encoder batch.")
    auto_recover: bool = Field(default=True, description="Attempt guarded re-registration when a mask is available.")
    fix_options: Object = Field(default_factory=dict, description="Overrides validated by the geometry policy's FixConfig.")
