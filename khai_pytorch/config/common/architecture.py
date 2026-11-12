# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Shared transformer-architecture fields used by more than one model."""

from typing import Annotated

from pydantic import Field

from khai.core.cv.schema.common import Count, Document, Fraction, Positive

HiddenDim = Annotated[Positive, Field(description="Transformer hidden width.")]
AttentionHeads = Annotated[Positive, Field(description="Transformer attention heads.")]
FeedForwardDim = Annotated[Positive, Field(description="Transformer feed-forward width.")]
EncoderLayers = Annotated[Count, Field(description="Transformer encoder layer count.")]
DecoderLayers = Annotated[Positive, Field(description="Transformer decoder layer count.")]
Dropout = Annotated[Fraction, Field(description="Transformer dropout rate.")]


class TransformerConfig(Document):
    """DETR-style transformer encoder/decoder dimensions."""

    hidden_dim: HiddenDim = 256
    nheads: AttentionHeads = 8
    dim_feedforward: FeedForwardDim = 2048
    enc_layers: EncoderLayers = 6
    dec_layers: DecoderLayers = 6
    dropout: Dropout = 0.0
    pre_norm: bool = Field(default=False, description="Pre-normalize transformer layers.")
