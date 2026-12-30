# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Typed Fast FoundationStereo experiment: the FoundationStereo experiment with the distilled architecture."""

from pydantic import Field

from khai_pytorch.config.models.fast_foundation_stereo.model import FastFoundationStereoModelConfig
from khai_pytorch.config.models.foundation_stereo.default_config import (
    ExperimentConfig as FoundationStereoExperimentConfig,
)


class ExperimentConfig(FoundationStereoExperimentConfig):
    """Complete Fast FoundationStereo experiment: stereo pair in, disparity out."""

    model: FastFoundationStereoModelConfig = Field(
        default_factory=FastFoundationStereoModelConfig, description="Network architecture settings."
    )
