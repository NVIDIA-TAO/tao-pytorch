# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""OneFormer train sections."""

from typing import Annotated

from pydantic import Field

from khai_pytorch.config.common.common_config import FineTuneConfig
from khai_pytorch.config.common.fields import (
    Epochs,
    LearningRate,
    TrainBatchSize,
    Tunable,
    WeightDecay,
)
from khai.core.cv.schema.common import Count, NonNegativeFloat, PositiveFloat


class OneFormerTrainConfig(FineTuneConfig):
    """AdamW fine-tuning with polynomial decay and optional gradient clipping."""

    epochs: Annotated[Epochs, Tunable(1, 100, default_search=False)] = 10
    batch_size: TrainBatchSize = 2
    lr: Annotated[LearningRate, Tunable(1e-6, 1e-3, scale="log")] = 0.00001
    weight_decay: Annotated[WeightDecay, Tunable(1e-6, 0.1, scale="log")] = 0.05
    backbone_multiplier: Annotated[NonNegativeFloat, Tunable(0.0, 1.0)] = Field(
        default=0.1,
        description="Backbone learning-rate multiplier.",
    )
    warmup_iters: Count = Field(default=0, description="Linear-warmup step count.")
    warmup_factor: NonNegativeFloat = Field(
        default=0.001,
        description="Learning-rate factor at warmup start.",
    )
    poly_power: NonNegativeFloat = Field(default=0.9, description="Polynomial decay exponent after warmup.")
    clip_norm: PositiveFloat | None = Field(
        default=1.0,
        description="Maximum gradient norm; null disables clipping.",
    )
