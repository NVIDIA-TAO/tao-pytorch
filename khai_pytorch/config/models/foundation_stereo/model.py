# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""FoundationStereo model sections."""

from typing import Annotated, Literal

from pydantic import Field

from khai.core.cv.schema.common import Document, Positive

NonNegativeInt = Annotated[int, Field(ge=0)]


class FoundationStereoBackboneConfig(Document):
    """Pretrained weights of the two feature encoders; empty paths start from random initialization (a full
    checkpoint holds both encoders' weights)."""

    depth_anything_v2_pretrained_path: str | None = Field(
        default="", description="Depth Anything V2 weights for the ViT feature encoder; empty or null for none."
    )
    edgenext_pretrained_path: str | None = Field(
        default="", description="EdgeNeXt weights for the convolutional feature encoder; empty or null for none."
    )
    use_bn: bool = Field(default=False, description="Use batch normalization in the Depth Anything V2 head.")
    use_clstoken: bool = Field(default=False, description="Use the ViT class token in the Depth Anything V2 head.")


class FoundationStereoModelConfig(Document):
    """FoundationStereo architecture: a ViT and EdgeNeXt feature encoder, a correlation cost volume with a
    hourglass aggregator and a selective GRU that refines the disparity."""

    encoder: Literal["vits", "vitb", "vitl"] = Field(default="vitl", description="Depth Anything V2 ViT size.")
    stereo_backbone: FoundationStereoBackboneConfig = Field(
        default_factory=FoundationStereoBackboneConfig, description="Feature-encoder weights and head options."
    )
    hidden_dims: list[Positive] = Field(
        default_factory=lambda: [128, 128, 128], min_length=1, max_length=3,
        description="Hidden widths of the GRU levels, one per level.",
    )
    n_gru_layers: int = Field(default=3, ge=1, le=3, description="Number of GRU levels.")
    corr_radius: int = Field(default=4, ge=2, le=8, description="Width of the correlation lookup window.")
    corr_levels: int = Field(default=2, ge=1, le=2, description="Levels in the correlation pyramid.")
    n_downsample: int = Field(default=2, ge=1, le=2, description="The disparity field is 1/2^n of the image.")
    cv_group: int = Field(default=8, ge=4, le=16, description="Groups of the group-wise correlation volume.")
    volume_dim: int = Field(default=32, ge=16, le=64, description="Channels of the cost volume.")
    concat_channel: Positive = Field(
        default=24, description="Channels of the concatenation volume; fixed by released checkpoints."
    )
    max_disparity: Positive = Field(
        default=416, description="Largest disparity in pixels the cost volume covers; fixed by released checkpoints."
    )
    train_iters: Positive = Field(default=22, description="GRU refinement iterations while training.")
    valid_iters: Positive = Field(default=22, description="GRU refinement iterations for inference and validation.")
    low_memory: int = Field(default=0, ge=0, le=4, description="Memory-saving level of the correlation lookup.")
    mixed_precision: bool = Field(default=False, description="Run the feature and update blocks under autocast.")
    gwc_feature_normalize: bool = Field(
        default=True,
        description="L2-normalize features before the group-wise correlation (FastFoundationStereo reads it).",
    )
