# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Mask Grounding DINO model sections."""

from typing import Annotated, Literal

from pydantic import Field, FiniteFloat

from khai_pytorch.config.common.architecture import TransformerConfig
from khai.core.cv.schema.common import Count, Fraction, NonNegativeFloat, Positive, PositiveFloat
from khai.core.cv.vocab import Name


class MaskGroundingDinoSwinBackbone(Name):
    """Registered Swin backbone release matching the staged weights."""

    SWIN_TINY_224_1K = "swin_tiny_224_1k"
    SWIN_TINY_PATCH4_WINDOW7_224 = "swin_tiny_patch4_window7_224"
    SWIN_BASE_224_22K = "swin_base_224_22k"
    SWIN_BASE_PATCH4_WINDOW7_224 = "swin_base_patch4_window7_224"
    SWIN_BASE_384_22K = "swin_base_384_22k"
    SWIN_BASE_PATCH4_WINDOW12_384 = "swin_base_patch4_window12_384"
    SWIN_LARGE_224_22K = "swin_large_224_22k"
    SWIN_LARGE_PATCH4_WINDOW7_224 = "swin_large_patch4_window7_224"
    SWIN_LARGE_384_22K = "swin_large_384_22k"
    SWIN_LARGE_PATCH4_WINDOW12_384 = "swin_large_patch4_window12_384"


class MaskGroundingDinoLogScale(Name):
    """Contrastive logit-scale policy; a numeric value may be given instead."""

    AUTO = "auto"
    NONE = "none"


class MaskGroundingDinoTwoStageType(Name):
    """Two-stage proposal variant used by the transformer."""

    NO = "no"
    STANDARD = "standard"


class MaskGroundingDinoActivation(Name):
    """Transformer feed-forward activation."""

    RELU = "relu"
    GELU = "gelu"
    GLU = "glu"
    PRELU = "prelu"
    SELU = "selu"
    SILU = "silu"


class MaskGroundingDinoModelConfig(TransformerConfig):
    """Architecture arguments accepted by the current MaskGDINOModel constructor."""

    backbone: MaskGroundingDinoSwinBackbone = Field(
        default=MaskGroundingDinoSwinBackbone.SWIN_TINY_224_1K,
        description="Swin backbone release matching the staged weights.",
    )
    num_queries: Positive = Field(default=900, description="Object query count.")
    num_region_queries: Count = Field(
        default=100,
        description="Region query count for the ReLA no-target head; 0 disables it.",
    )
    log_scale: FiniteFloat | MaskGroundingDinoLogScale | None = Field(
        default=None,
        description="Contrastive logit scale: 'auto' learns it, 'none' disables it, a number fixes it; "
        "null uses the model default.",
    )
    class_embed_bias: bool = Field(default=True, description="Bias on the class-embedding projection.")
    text_encoder_type: str | None = Field(
        default=None,
        description="Staged local BERT directory; required before execution.",
    )
    pretrained_backbone_path: None = Field(
        default=None,
        description="Only complete model checkpoints are supported.",
    )
    train_backbone: bool = Field(default=True, description="Train the backbone alongside the transformer.")
    num_feature_levels: Positive = Field(
        default=4,
        description="Feature pyramid levels fed to the transformer.",
    )
    dec_n_points: Positive = Field(default=4, description="Deformable sampling points per decoder layer.")
    enc_n_points: Positive = Field(default=4, description="Deformable sampling points per encoder layer.")
    aux_loss: bool = Field(default=True, description="Supervise intermediate decoder layers.")
    dilation: Literal[False] = Field(
        default=False,
        description="Dilated backbone variant; only False is supported.",
    )
    export: bool = Field(default=False, description="Export-mode build flag.")
    activation_checkpoint: bool = Field(
        default=True,
        description="Checkpoint transformer layers to save memory.",
    )
    return_interm_indices: tuple[Annotated[int, Field(ge=0, le=4)], ...] = Field(
        default=(1, 2, 3, 4),
        min_length=1,
        description="Backbone feature levels fed to the transformer.",
    )
    pre_norm: Literal[False] = Field(
        default=False,
        description="Pre-normalize encoder layers; only False is supported.",
    )
    two_stage_type: MaskGroundingDinoTwoStageType = Field(
        default=MaskGroundingDinoTwoStageType.STANDARD,
        description="Two-stage proposal variant.",
    )
    embed_init_tgt: bool = Field(default=True, description="Initialize target queries from embeddings.")
    dec_pred_bbox_embed_share: bool = Field(
        default=True,
        description="Share box-prediction layers across decoder layers.",
    )
    two_stage_bbox_embed_share: bool = Field(
        default=False,
        description="Share the two-stage box-prediction layer.",
    )
    two_stage_class_embed_share: bool = Field(
        default=False,
        description="Share the two-stage class-prediction layer.",
    )
    pe_temperatureH: PositiveFloat = Field(
        default=20,
        description="Position-encoding temperature on the height axis.",
    )
    pe_temperatureW: PositiveFloat = Field(
        default=20,
        description="Position-encoding temperature on the width axis.",
    )
    transformer_activation: MaskGroundingDinoActivation = Field(
        default=MaskGroundingDinoActivation.RELU,
        description="Feed-forward activation in the transformer.",
    )
    use_text_enhancer: bool = Field(default=True, description="Enable the text-enhancer module.")
    use_fusion_layer: bool = Field(default=True, description="Enable the image/text fusion layer.")
    use_text_cross_attention: bool = Field(
        default=True,
        description="Enable text cross-attention in the decoder.",
    )
    text_dropout: Fraction = Field(default=0.0, description="Text-enhancer dropout rate.")
    fusion_dropout: Fraction = Field(default=0.0, description="Fusion-layer dropout rate.")
    fusion_droppath: Fraction = Field(default=0.1, description="Fusion-layer drop-path rate.")
    use_dn: bool = Field(default=False, description="Use denoising training.")
    dn_number: Count = Field(default=100, description="Denoising query count.")
    dn_box_noise_scale: NonNegativeFloat = Field(default=1.0, description="Denoising box-noise scale.")
    dn_label_noise_ratio: Fraction = Field(
        default=0.5,
        description="Fraction of labels flipped for denoising.",
    )
    sub_sentence_present: bool = Field(default=True, description="Use sub-sentence text prompts.")
    max_text_len: Positive = Field(default=256, description="Maximum text token length.")
    has_mask: Literal[True] = Field(default=True, description="Produce mask outputs; only True is supported.")
