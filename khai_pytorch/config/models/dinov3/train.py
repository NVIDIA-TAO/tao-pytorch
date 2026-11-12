# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""DINOv3 train sections."""

from typing import Annotated

from pydantic import Field

from khai_pytorch.config.common.common_config import FineTuneConfig
from khai_pytorch.config.common.fields import Epochs, LearningRate, Tunable, WeightDecay
from khai_pytorch.config.models.dinov3.dataset import DINOv3AugmentationConfig
from khai.core.cv.schema.common import Count, Fraction, Positive, PositiveFloat


class DINOv3TrainConfig(FineTuneConfig):
    """Contrastive fine-tuning of the final vision-transformer blocks."""

    epochs: Annotated[Epochs, Tunable(1, 50, default_search=False)] = 3
    batch_size: int = Field(default=32, ge=2, description="Images per contrastive batch; at least two.")
    lr: Annotated[LearningRate, Tunable(1e-6, 1e-3, scale="log")] = 0.00001
    weight_decay: Annotated[WeightDecay, Tunable(1e-6, 0.1, scale="log")] = 0.05
    warmup_fraction: Fraction = Field(
        default=0.1,
        description="Fraction of optimizer updates used for warmup.",
    )
    temperature: Annotated[PositiveFloat, Tunable(0.01, 0.2, scale="log")] = Field(
        default=0.05, description="Contrastive-loss temperature."
    )
    trainable_blocks: Annotated[Count, Tunable(1, 12)] = Field(
        default=2, description="Final transformer blocks to train."
    )
    images_per_identity: Positive = Field(default=4, description="Images sampled for each training identity.")
    augmentation: DINOv3AugmentationConfig = Field(
        default_factory=DINOv3AugmentationConfig,
        description="Random crops and flips applied per training view.",
    )
