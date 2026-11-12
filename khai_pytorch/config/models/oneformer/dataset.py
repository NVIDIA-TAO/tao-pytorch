# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""OneFormer dataset sections."""

from pydantic import Field

from khai_pytorch.config.common.fields import (
    HFlipProbability,
    ImageSide,
    RGBMean,
    RGBStd,
)
from khai.core.cv.schema.common import Document, Positive, PositiveFloat


class OneFormerDatasetConfig(Document):
    """Image normalization, token lengths and training/evaluation resizing."""

    task_seq_len: Positive = Field(default=77, description="Task-prompt token length.")
    max_seq_len: Positive = Field(default=77, description="Caption token length.")
    pixel_mean: RGBMean = Field(
        default=(0.485, 0.456, 0.406),
        description="RGB channel means used to normalize images.",
    )
    pixel_std: RGBStd = Field(
        default=(0.229, 0.224, 0.225),
        description="Positive RGB channel standard deviations.",
    )
    test_min_size: ImageSide = Field(
        default=512,
        description="Evaluation resize target for the shorter image side.",
    )
    test_max_size: ImageSide = Field(default=2048, description="Maximum evaluation image side length.")
    train_crop_size: ImageSide = Field(default=512, description="Square training crop size in pixels.")
    min_scale: PositiveFloat = Field(default=0.5, description="Minimum random shorter-side scale factor.")
    max_scale: PositiveFloat = Field(default=2.0, description="Maximum random shorter-side scale factor.")
    hflip_probability: HFlipProbability = 0.5
    max_size_factor: Positive = Field(
        default=4,
        description="Largest resize bound as a multiple of the crop size.",
    )
