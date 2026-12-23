# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Typed Mask Grounding DINO configuration and generated validation schema."""

from typing import ClassVar

from pydantic import Field

from khai_pytorch.config.common.common_config import (
    ImageNormalizationConfig,
    RuntimeConfig,
    TaskOptionsConfig,
)
from khai_pytorch.config.common.fields import Seed
from khai_pytorch.config.models.mask_grounding_dino.model import MaskGroundingDinoModelConfig
from khai_pytorch.config.models.mask_grounding_dino.train import (
    MaskGroundingDinoTrainConfig,
    MaskGroundingDinoTrainEnvironmentConfig,
)
from khai.core.cv.api import Fraction, Positive


class ExperimentConfig(RuntimeConfig, ImageNormalizationConfig):
    """Grounding experiment preserving the current training and inference interfaces."""

    seed: Seed = 123
    model: MaskGroundingDinoModelConfig = Field(
        default_factory=MaskGroundingDinoModelConfig,
        description="MaskGDINOModel architecture arguments.",
    )
    train_env: MaskGroundingDinoTrainEnvironmentConfig = Field(
        default_factory=MaskGroundingDinoTrainEnvironmentConfig,
        description="String-valued training controls read through the worker's environment aliases.",
    )
    train: MaskGroundingDinoTrainConfig = Field(
        default_factory=MaskGroundingDinoTrainConfig,
        description="Optimizer and set-criterion settings.",
    )
    image_size: int = Field(
        default=800,
        ge=64,
        le=2048,
        description="Resize target for the longer image side.",
    )
    score_threshold: Fraction = Field(
        default=0.3,
        description="Minimum score retained during output decoding.",
    )
    mask_threshold: Fraction = Field(default=0.5, description="Probability threshold for binary masks.")
    ioi_threshold: Fraction = Field(
        default=0.5,
        description="Intersection-over-instance mask filtering threshold.",
    )
    num_select: Positive = Field(
        default=100,
        description="Maximum decoded predictions, capped by query count.",
    )

    # The declared drop/rename list the published configuration carries: stored configs written
    # while the worker environment carried the four never-read ``KHAI_DEFT_*`` controls still
    # load — every gate drops the keys before validating
    # (``khai.core.cv.config.paths.upgrade_config``).
    LEGACY: ClassVar[list[dict[str, str]]] = [
        *TaskOptionsConfig.LEGACY,
        {"drop": "train_env.KHAI_DEFT_MINING_THRESHOLD", "reason": "never read"},
        {"drop": "train_env.KHAI_DEFT_HARD_THRESHOLD", "reason": "never read"},
        {"drop": "train_env.KHAI_DEFT_ITERATION", "reason": "never read"},
        {"drop": "train_env.KHAI_DEFT_ITERATIONS_TOTAL", "reason": "never read"},
    ]
