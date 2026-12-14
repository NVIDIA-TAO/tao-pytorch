# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""FoundationPose stage selection and stage-specific learning rates."""

from khai.core.cv.schema.common import Document, Positive, PositiveFloat
from khai.core.cv.vocab import Name
from pydantic import Field

from khai_pytorch.config.common.fields import Epochs


class FoundationPoseStage(Name):
    """Head or heads to fine-tune."""

    REFINER = "refiner"
    SCORER = "scorer"
    JOINT = "joint"


class FoundationPoseTrainConfig(Document):
    """Optimization settings for the RGB-D pose model."""

    stage: FoundationPoseStage = Field(default=FoundationPoseStage.JOINT, description="Pose training stage.")
    epochs: Epochs = 5
    batch_size: Positive = Field(default=1, description="Number of object instances per training batch.")
    refiner_lr: PositiveFloat = Field(default=1e-6, description="Learning rate for the refiner parameters.")
    scorer_lr: PositiveFloat = Field(default=2e-6, description="Learning rate for the scorer parameters.")
