# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""SigLIP2-PAS train sections."""

from pydantic import Field

from khai_pytorch.config.models.siglip2.train import (
    SigLIP2LossMaskMode,
    SigLIP2TrainConfig,
)


class SigLIP2PasTrainConfig(SigLIP2TrainConfig):
    """PAS leaves metadata-compatible off-diagonal pairs out of the loss, as TAO's PAS training does."""

    siglip_loss_mask_mode: SigLIP2LossMaskMode = Field(
        default=SigLIP2LossMaskMode.ATTRIBUTE_PLUS_ACCESSORY_MATCH_IGNORE,
        description="How SigLIP positives/negatives are masked or promoted from PAS metadata.",
    )
