# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""SegFormer model sections."""

from pydantic import Field

from khai.core.cv.schema.common import Document, Positive, PositiveFloat
from khai.core.cv.vocab import Name


class SegFormerMitBackbone(Name):
    """SegFormer MiT backbone size matching a staged checkpoint."""

    MIT_B0 = "mit_b0"
    MIT_B1 = "mit_b1"
    MIT_B2 = "mit_b2"
    MIT_B3 = "mit_b3"
    MIT_B4 = "mit_b4"
    MIT_B5 = "mit_b5"


class SegFormerModelConfig(Document):
    """MiT backbone and segmentation decoder."""

    backbone: SegFormerMitBackbone = Field(
        default=SegFormerMitBackbone.MIT_B0,
        description="MiT backbone size matching the staged checkpoint.",
    )
    embed_dim: Positive = Field(default=256, description="Segmentation decoder embedding width.")
    layer_norm_eps: PositiveFloat | None = Field(
        default=None,
        description="LayerNorm epsilon; null keeps architecture defaults.",
    )
    freeze_backbone: bool = Field(default=False, description="Freeze backbone parameters during fine-tuning.")
