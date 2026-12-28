# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Typed FoundationStereo experiment built from shared operation defaults."""

from pydantic import Field

from khai_pytorch.config.common.common_config import (
    CheckpointLoadingConfig,
    ImageNormalizationConfig,
    RuntimeConfig,
)
from khai_pytorch.config.models.foundation_stereo.deploy import FoundationStereoExportConfig
from khai_pytorch.config.models.foundation_stereo.model import FoundationStereoModelConfig
from khai.core.cv.schema.common import Document, Positive


class FoundationStereoInferenceConfig(Document):
    """Disparity inference settings."""

    iters: Positive | None = Field(
        default=None, description="GRU refinement iterations; null uses model.valid_iters."
    )


class ExperimentConfig(RuntimeConfig, ImageNormalizationConfig, CheckpointLoadingConfig):
    """Complete FoundationStereo experiment: stereo pair in, disparity out."""

    model: FoundationStereoModelConfig = Field(
        default_factory=FoundationStereoModelConfig, description="Network architecture settings."
    )
    inference: FoundationStereoInferenceConfig = Field(
        default_factory=FoundationStereoInferenceConfig, description="Disparity inference settings."
    )
    export: FoundationStereoExportConfig = Field(
        default_factory=FoundationStereoExportConfig, description="Fixed-resolution ONNX export settings."
    )
