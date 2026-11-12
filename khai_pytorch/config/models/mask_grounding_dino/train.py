# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Mask Grounding DINO train sections."""

from typing import Annotated

from pydantic import Field

from khai_pytorch.config.common.fields import Tunable
from khai.core.cv.schema.common import Document, Fraction, NonNegativeFloat, PositiveFloat

PositiveIntegerText = Annotated[str, Field(pattern=r"^[1-9][0-9]*$")]


PositiveRateText = Annotated[
    str,
    Field(pattern=r"^(0*[1-9][0-9]*(\.[0-9]*)?|0*\.?0*[1-9][0-9]*|0*\.[0-9]*[1-9][0-9]*)([eE][-+]?[0-9]+)?$"),
]


class MaskGroundingDinoTrainEnvironmentConfig(Document):
    """String-valued training controls retained for the existing worker interface."""

    epochs: PositiveIntegerText = Field(
        default="5",
        alias="KHAI_DEFT_EPOCHS",
        description="Training epochs.",
    )
    batch_size: PositiveIntegerText = Field(
        default="8",
        alias="KHAI_DEFT_BATCH_SIZE",
        description="Samples accumulated per optimizer update.",
    )
    workers: str = Field(
        default="8",
        alias="KHAI_DEFT_WORKERS",
        pattern=r"^[0-9]+$",
        description="Data-loader worker processes; not read by the current worker.",
    )
    learning_rate: PositiveRateText = Field(
        default="0.00008",
        alias="KHAI_DEFT_LEARNING_RATE",
        description="Optimizer learning rate.",
    )
    backbone_learning_rate: PositiveRateText = Field(
        default="0.000008",
        alias="KHAI_DEFT_BACKBONE_LEARNING_RATE",
        description="Backbone learning rate.",
    )
    mining_threshold: str = Field(
        default="0.7",
        alias="KHAI_DEFT_MINING_THRESHOLD",
        description="Not read by the current worker; kept for TAO compatibility.",
    )
    hard_threshold: str = Field(
        default="0.3",
        alias="KHAI_DEFT_HARD_THRESHOLD",
        description="Not read by the current worker; kept for TAO compatibility.",
    )
    iteration: str = Field(
        default="1",
        alias="KHAI_DEFT_ITERATION",
        description="Not read by the current worker; kept for TAO compatibility.",
    )
    iterations_total: str = Field(
        default="1",
        alias="KHAI_DEFT_ITERATIONS_TOTAL",
        description="Not read by the current worker; kept for TAO compatibility.",
    )


class MaskGroundingDinoMatcherConfig(Document):
    """Hungarian assignment costs for classes, boxes and generalized IoU."""

    cost_class: NonNegativeFloat = Field(default=2.0, description="Class-matching cost.")
    cost_bbox: NonNegativeFloat = Field(default=5.0, description="Box-matching cost.")
    cost_giou: NonNegativeFloat = Field(default=2.0, description="Generalized-IoU matching cost.")
    focal_alpha: Fraction = Field(default=0.25, description="Focal-loss alpha used for matching costs.")


class MaskGroundingDinoTrainConfig(Document):
    """Optimizer and set-criterion settings; epochs and rates remain in train_env."""

    weight_decay: Annotated[NonNegativeFloat, Tunable(1e-6, 0.1, scale="log")] = Field(
        default=0.0001, description="AdamW weight decay."
    )
    clip_norm: PositiveFloat = Field(default=0.1, description="Maximum gradient norm.")
    focal_alpha: Fraction = Field(default=0.25, description="Focal-loss alpha.")
    focal_gamma: NonNegativeFloat = Field(default=2.0, description="Focal-loss gamma.")
    matcher: MaskGroundingDinoMatcherConfig = Field(
        default_factory=MaskGroundingDinoMatcherConfig, description="Hungarian assignment costs."
    )
    loss_weights: dict[str, NonNegativeFloat] = Field(
        default_factory=lambda: {
            "loss_ce": 2,
            "loss_bbox": 5,
            "loss_giou": 2,
            "loss_mask": 2,
            "loss_dice": 5,
            "loss_rela_nt": 1,
            "loss_rela_minimap": 1,
            "loss_rela_union_mask": 1,
        },
        description="Loss weights by full term name or auxiliary/relation term prefix.",
    )
