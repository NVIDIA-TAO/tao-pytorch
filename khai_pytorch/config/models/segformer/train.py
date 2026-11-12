# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""SegFormer train sections."""

from typing import Annotated

from pydantic import Field

from khai_pytorch.config.common.common_config import (
    FineTuneConfig,
)
from khai_pytorch.config.common.fields import (
    AdamBeta,
    Epochs,
    LearningRate,
    TrainBatchSize,
    Tunable,
    WeightDecay,
)
from khai.core.cv.schema.common import Fraction, Positive, PositiveFloat
from khai.core.cv.vocab import Name


class SegFormerLRPolicy(Name):
    """Learning-rate schedule followed during fine-tuning."""

    LINEAR = "linear"
    STEP = "step"


class SegFormerOptimizerName(Name):
    """Optimizer algorithm used for fine-tuning."""

    ADAMW = "adamw"
    ADAM = "adam"
    SGD = "sgd"


class SegFormerTrainConfig(FineTuneConfig):
    """Optimizer and schedule for backbone and decoder fine-tuning."""

    epochs: Annotated[Epochs, Tunable(1, 100, default_search=False)] = 10
    batch_size: TrainBatchSize = 4
    lr: Annotated[LearningRate, Tunable(1e-6, 1e-3, scale="log")] = 0.00006
    weight_decay: Annotated[WeightDecay, Tunable(1e-6, 0.1, scale="log")] = 0.01
    policy: SegFormerLRPolicy = Field(default=SegFormerLRPolicy.LINEAR, description="Learning-rate schedule.")
    optimizer: SegFormerOptimizerName = Field(
        default=SegFormerOptimizerName.ADAMW, description="Optimizer algorithm."
    )
    decoder_lr_multiplier: Annotated[PositiveFloat, Tunable(1.0, 20.0)] = Field(
        default=10.0,
        description="Decoder learning-rate multiplier.",
    )
    betas: tuple[AdamBeta, AdamBeta] = Field(default=(0.9, 0.999), description="Adam beta coefficients.")
    momentum: Fraction = Field(default=0.9, description="SGD momentum, when SGD is selected.")
    warmup_fraction: Fraction = Field(
        default=0.01,
        description="Fraction of optimizer steps used for linear warmup.",
    )
    warmup_start_ratio: PositiveFloat = Field(
        default=0.000001,
        description="Learning-rate ratio at the start of warmup.",
    )
    step_gamma: PositiveFloat = Field(default=0.1, description="Step-policy decay factor.")
    step_divisions: Positive = Field(
        default=3,
        description="Epoch divisions after which the step policy decays the rate.",
    )
