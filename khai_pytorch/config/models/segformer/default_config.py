# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Typed SegFormer semantic-segmentation configuration and generated validation schema."""

from pydantic import Field

from khai_pytorch.config.common.common_config import (
    CheckpointLoadingConfig,
    ImageNormalizationConfig,
    RuntimeConfig,
)
from khai_pytorch.config.common.fields import (
    ImageSide,
    RGBMean,
    RGBStd,
    Seed,
)
from khai_pytorch.config.models.segformer.dataset import SegFormerAugmentationConfig
from khai_pytorch.config.models.segformer.model import SegFormerModelConfig
from khai_pytorch.config.models.segformer.train import SegFormerTrainConfig


class ExperimentConfig(RuntimeConfig, ImageNormalizationConfig, CheckpointLoadingConfig):
    """SegFormer experiment preserving the worker's flat preprocessing fields."""

    seed: Seed = 1234
    model: SegFormerModelConfig = Field(
        default_factory=SegFormerModelConfig,
        description="Backbone and decoder settings.",
    )
    train: SegFormerTrainConfig = Field(
        default_factory=SegFormerTrainConfig,
        description="Optimizer and schedule settings.",
    )
    num_classes: int = Field(
        default=150,
        ge=1,
        le=255,
        description="Segmentation classes; 255 is reserved as an ignore label.",
    )
    img_size: ImageSide = Field(default=512, description="Square input image size in pixels.")
    mean: RGBMean = (0.5, 0.5, 0.5)
    std: RGBStd = (0.5, 0.5, 0.5)
    augmentation: SegFormerAugmentationConfig = Field(
        default_factory=SegFormerAugmentationConfig,
        description="Image/mask augmentation pipeline.",
    )
