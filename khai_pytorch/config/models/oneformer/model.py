# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""OneFormer model sections."""

from typing import Annotated, Literal

from pydantic import Field

from khai_pytorch.config.common.architecture import DecoderLayers, Dropout, EncoderLayers, TransformerConfig
from khai.core.cv.schema.common import Count, Document, Fraction, NonNegativeFloat, Positive, PositiveFloat
from khai.core.cv.vocab import Name


class OneFormerFeatureLevel(Name):
    """A Swin backbone feature level."""

    RES2 = "res2"
    RES3 = "res3"
    RES4 = "res4"
    RES5 = "res5"


class OneFormerNormType(Name):
    """Normalization layer applied in the pixel decoder; empty selects none."""

    GN = "GN"
    BN = "BN"
    SYNC_BN = "SyncBN"
    LN = "LN"
    EMPTY = ""


FeatureLevels = Annotated[tuple[OneFormerFeatureLevel, ...], Field(min_length=1)]


SwinStages = tuple[Positive, Positive, Positive, Positive]


class OneFormerSwinConfig(Document):
    """Four-stage Swin backbone, matching the staged model checkpoint."""

    pretrain_img_size: Positive = Field(default=224, description="Backbone pre-training image size.")
    patch_size: Positive = Field(default=4, description="Patch embedding side length.")
    embed_dim: Positive = Field(default=96, description="Backbone embedding width.")
    depths: SwinStages = Field(default=(2, 2, 6, 2), description="Block count per Swin stage.")
    num_heads: SwinStages = Field(default=(3, 6, 12, 24), description="Attention heads per Swin stage.")
    window_size: Positive = Field(default=7, description="Shifted-window side length.")
    mlp_ratio: PositiveFloat = Field(default=4.0, description="MLP hidden-width ratio.")
    qkv_bias: bool = Field(default=True, description="Add attention QKV biases.")
    qk_scale: PositiveFloat | None = Field(
        default=None,
        description="Attention scale override; null uses the head-dimension default.",
    )
    drop_rate: Fraction = Field(default=0.0, description="Dropout rate.")
    attn_drop_rate: Fraction = Field(default=0.0, description="Attention dropout rate.")
    drop_path_rate: Fraction = Field(default=0.3, description="Stochastic depth rate.")
    ape: bool = Field(default=False, description="Use absolute position embedding.")
    patch_norm: bool = Field(default=True, description="Normalize patch embeddings.")
    use_checkpoint: bool = Field(default=False, description="Checkpoint transformer blocks to save memory.")
    out_features: FeatureLevels = Field(
        default=("res2", "res3", "res4", "res5"),
        description="Feature levels handed to the pixel decoder.",
    )


class OneFormerBackboneConfig(Document):
    """Swin is the backbone implemented by the current OneFormer worker."""

    name: Literal["D2SwinTransformer"] = Field(
        default="D2SwinTransformer",
        description="Backbone implementation; only the detectron2 Swin transformer is supported.",
    )
    swin: OneFormerSwinConfig = Field(
        default_factory=OneFormerSwinConfig, description="Swin transformer settings."
    )


class OneFormerSegmentationHeadConfig(Document):
    """Multi-scale pixel decoder and semantic output classes."""

    pixel_decoder_name: Literal["MSDeformAttnPixelDecoder"] = Field(
        default="MSDeformAttnPixelDecoder",
        description="Pixel decoder implementation.",
    )
    in_features: FeatureLevels = Field(
        default=("res3", "res4", "res5"),
        description="Backbone feature levels decoded by the pixel decoder.",
    )
    convs_dim: Positive = Field(default=256, description="Pixel decoder convolution width.")
    mask_dim: Positive = Field(default=256, description="Mask embedding width.")
    norm: OneFormerNormType | None = Field(
        default=OneFormerNormType.GN,
        description="Normalization layer; null or empty selects none.",
    )
    common_stride: Positive = Field(default=4, description="Output stride of the decoded features.")
    transformer_enc_layers: Count = Field(default=6, description="Extra transformer encoder layers.")
    num_classes: Positive = Field(default=150, description="Number of semantic output classes.")


class OneFormerDecoderConfig(TransformerConfig):
    """Query decoder and the loss settings used by the OneFormer criterion."""

    transformer_decoder_name: Literal["ContrastiveMultiScaleMaskedTransformerDecoder"] = Field(
        default="ContrastiveMultiScaleMaskedTransformerDecoder",
        description="Query decoder implementation.",
    )
    transformer_in_feature: Literal["multi_scale_pixel_decoder"] = Field(
        default="multi_scale_pixel_decoder",
        description="Feature consumed by the query decoder.",
    )
    dec_layers: DecoderLayers = 10
    class_dec_layers: Count = Field(default=2, description="Class-query decoder layer count.")
    enc_layers: EncoderLayers = 0
    enforce_input_proj: bool = Field(default=False, description="Force input projection in the decoder.")
    num_object_queries: Positive = Field(default=150, description="Object query count.")
    dropout: Dropout = 0.1
    use_task_norm: bool = Field(default=True, description="Normalize task-conditioned queries.")
    class_weight: NonNegativeFloat = Field(
        default=2.0,
        description="Classification loss weight; also the matcher class cost.",
    )
    mask_weight: NonNegativeFloat = Field(
        default=5.0,
        description="Mask loss weight; also the matcher mask cost.",
    )
    dice_weight: NonNegativeFloat = Field(default=5.0, description="Dice loss weight.")
    contrastive_weight: NonNegativeFloat = Field(default=0.5, description="Contrastive loss weight.")
    no_object_weight: NonNegativeFloat = Field(default=0.1, description="No-object class coefficient.")
    contrastive_temperature: PositiveFloat = Field(default=0.07, description="Contrastive loss temperature.")
    train_num_points: Positive = Field(default=12544, description="Points sampled for mask-loss training.")
    oversample_ratio: float = Field(
        default=3.0,
        ge=1,
        allow_inf_nan=False,
        description="Point-sampling oversample ratio.",
    )
    importance_sample_ratio: Fraction = Field(
        default=0.75,
        description="Fraction of points sampled by importance.",
    )
    deep_supervision: bool = Field(default=True, description="Supervise intermediate decoder layers.")


class OneFormerTextEncoderConfig(Document):
    """Text-transformer dimensions used for contrastive supervision."""

    context_length: Positive = Field(default=77, description="Text token context length.")
    width: Positive = Field(default=256, description="Text transformer width.")
    num_layers: Positive = Field(default=6, description="Text transformer layer count.")
    vocab_size: Positive = Field(default=49408, description="Text vocabulary size.")
    proj_num_layers: Positive = Field(default=2, description="Projection layer count.")
    n_ctx: Count = Field(default=16, description="Learned context token count.")


class OneFormerModelConfig(Document):
    """OneFormer architecture sections consumed by the worker."""

    backbone: OneFormerBackboneConfig = Field(
        default_factory=OneFormerBackboneConfig,
        description="Backbone implementation and settings.",
    )
    sem_seg_head: OneFormerSegmentationHeadConfig = Field(
        default_factory=OneFormerSegmentationHeadConfig,
        description="Multi-scale pixel decoder and output classes.",
    )
    one_former: OneFormerDecoderConfig = Field(
        default_factory=OneFormerDecoderConfig,
        description="Query decoder and criterion settings.",
    )
    text_encoder: OneFormerTextEncoderConfig = Field(
        default_factory=OneFormerTextEncoderConfig,
        description="Text-transformer dimensions for contrastive supervision.",
    )
