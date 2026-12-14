# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Validated FoundationPose training and inference settings."""

from khai.core.cv.schema.common import Document
from pydantic import Field

from khai_pytorch.config.common.choices import Device
from khai_pytorch.config.common.fields import Seed
from khai_pytorch.config.models.foundationpose.dataset import (
    FoundationPoseDatasetConfig,
)
from khai_pytorch.config.models.foundationpose.deploy import (
    FoundationPoseInferenceConfig,
)
from khai_pytorch.config.models.foundationpose.train import FoundationPoseTrainConfig


class ExperimentConfig(Document):
    """Fine-tune or run the released RGB-D heads on BOP scenes."""

    device: Device = Field(default=Device.CUDA, description="Compute device used by the worker.")
    seed: Seed = 0
    dataset: FoundationPoseDatasetConfig = Field(
        default_factory=FoundationPoseDatasetConfig, description="BOP input directories."
    )
    train: FoundationPoseTrainConfig = Field(
        default_factory=FoundationPoseTrainConfig, description="Pose fine-tuning settings."
    )
    inference: FoundationPoseInferenceConfig = Field(
        default_factory=FoundationPoseInferenceConfig, description="Registration, tracking and correction settings."
    )
