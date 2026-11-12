# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Typed DINOv3 image-retrieval configuration and generated validation schema."""

from pydantic import Field

from khai_pytorch.config.common.common_config import (
    ImageNormalizationConfig,
    ModelDtypeConfig,
    RuntimeConfig,
)
from khai_pytorch.config.models.dinov3.model import DINOv3ModelConfig
from khai_pytorch.config.models.dinov3.train import DINOv3TrainConfig


class ExperimentConfig(RuntimeConfig, ImageNormalizationConfig, ModelDtypeConfig):
    """DINOv3 experiment using the current worker's configuration keys."""

    model: DINOv3ModelConfig = Field(
        default_factory=DINOv3ModelConfig,
        description="Backbone architecture settings.",
    )
    train: DINOv3TrainConfig = Field(
        default_factory=DINOv3TrainConfig,
        description="Contrastive fine-tuning settings.",
    )
    image_size: int = Field(default=256, ge=16, description="Square input image size in pixels.")
