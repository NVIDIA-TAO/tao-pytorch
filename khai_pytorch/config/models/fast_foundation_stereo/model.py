# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Fast FoundationStereo model sections: the FoundationStereo architecture with configurable layer widths."""

from pydantic import Field

from khai_pytorch.config.models.foundation_stereo.model import FoundationStereoModelConfig
from khai.core.cv.schema.common import Positive


class FastFoundationStereoModelConfig(FoundationStereoModelConfig):
    """The distilled network: one GRU level and per-layer widths that the released checkpoints fix. A width left
    null takes the value the network derives from ``hidden_dims`` and ``volume_dim``."""

    motion_encoder_widths: list[Positive] = Field(
        default_factory=lambda: [256, 256, 64, 64], min_length=4, max_length=4,
        description="Motion encoder convc1, convc2, convd1 and convd2 output widths.",
    )
    motion_encoder_final: Positive | None = Field(
        default=None, description="Motion encoder final width; null uses hidden_dims[0] - 1."
    )
    gru_hidden: Positive | None = Field(default=None, description="Selective GRU hidden width; null uses hidden_dims[0].")
    gru_gating_conv_widths: list[Positive] | None = Field(
        default=None, min_length=2, max_length=2,
        description="Selective GRU conv0 and conv1 widths; null derives them from the input width.",
    )
    disp_head_input_dim: Positive | None = Field(
        default=None, description="Disparity head input width; null uses the hidden width."
    )
    disp_head_intermediate: Positive | None = Field(
        default=None, description="Disparity head intermediate width; null uses the input width."
    )
    disp_head_pwconv1_widths: list[Positive] | None = Field(
        default=None, min_length=2, max_length=2,
        description="Disparity head pointwise-conv widths per encoder; null uses 4 x the intermediate width.",
    )
    mask_widths: list[Positive] = Field(
        default_factory=lambda: [64, 32], min_length=2, max_length=2,
        description="Widths of the upsampling-mask layers 0 and 2.",
    )
    stem_2_widths: list[Positive] = Field(
        default_factory=lambda: [32, 32], min_length=2, max_length=2, description="Widths of the two stem_2 layers."
    )
    spx_2_gru_widths: list[Positive] = Field(
        default_factory=lambda: [32, 32, 32, 32], min_length=4, max_length=4,
        description="Input, middle, remainder and output widths of the spx_2_gru upsampler.",
    )
    spx_gru_out: Positive = Field(default=9, description="Output channels of the spx_gru upsampler.")
    classifier_mid: Positive | None = Field(
        default=None, description="Classifier middle width; null uses volume_dim // 2."
    )
    cnet_conv04_widths: list[Positive] | None = Field(
        default=None, min_length=2, max_length=2,
        description="Output widths of the context network's two heads; null uses hidden_dims[0] for both.",
    )
    cam_mid_channels: Positive | None = Field(
        default=None, description="Hidden width of the channel attention; null uses channels // 16."
    )
    cost_agg_conv_patch_padding: list[int] | None = Field(
        default=None, min_length=3, max_length=3,
        description="Padding of the hourglass patch convolution; null uses [1, 1, 0].",
    )
