# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""SigLIP2 train sections."""

import math
from typing import Annotated, Literal

from pydantic import Field

from khai_pytorch.config.common.common_config import (
    TrainConfig,
)
from khai_pytorch.config.common.fields import AdamBeta, Epochs, Tunable
from khai_pytorch.config.common.peft import (
    LoRAAlpha,
    LoRABlocks,
    LoRADropout,
    LoRARank,
    LoRATargetConfig,
)
from khai.core.cv.schema.common import Count, Document, NonNegativeFloat, Positive, PositiveFloat
from khai.core.cv.vocab import Name


class SigLIP2LRScheduler(Name):
    """Learning-rate schedule after warmup."""

    COSINE = "cosine"
    CONSTANT = "constant"
    LINEAR = "linear"


class SigLIP2LossType(Name):
    """Pairwise loss variant."""

    SIGLIP = "siglip"
    CLIP = "clip"


class SigLIP2LossDistImpl(Name):
    """Sigmoid-loss gather implementation."""

    GATHER = "gather"
    LOCAL = "local"


class SigLIP2LossMaskMode(Name):
    """Positive/negative masking by PAS metadata."""

    NONE = "none"
    ATTRIBUTE_MATCH_IGNORE = "attribute_match_ignore"
    ATTRIBUTE_PLUS_ACCESSORY_MATCH_IGNORE = "attribute_plus_accessory_match_ignore"
    ATTRIBUTE_MATCH_POSITIVE = "attribute_match_positive"
    ATTRIBUTE_PLUS_ACCESSORY_MATCH_POSITIVE = "attribute_plus_accessory_match_positive"


class SigLIP2PositiveNormalization(Name):
    """How promoted-positive weights are normalized."""

    PER_PAIR = "per_pair"
    PER_QUERY = "per_query"


class SigLIP2Precision(Name):
    """Training weight precision."""

    FP16 = "fp16"
    FP32 = "fp32"
    BF16 = "bf16"


class SigLIP2LRPulseConfig(Document):
    """A temporary learning-rate multiplier on top of the schedule (both towers and the logit parameters)."""

    start_step: Count = Field(description="First optimizer step at which the multiplier applies.")
    steps: Positive = Field(description="Number of consecutive optimizer steps the multiplier applies for.")
    factor: PositiveFloat = Field(description="Multiplier applied to every parameter group's scheduled learning rate.")


class SigLIP2OptimConfig(Document):
    """AdamW tower learning rates and step-based scheduling."""

    optimizer_type: Literal["adamw"] = Field(
        default="adamw",
        description="Optimizer algorithm; only AdamW is supported.",
    )
    vision_lr: Annotated[PositiveFloat, Tunable(1e-6, 1e-3, scale="log")] = Field(
        default=0.0001,
        description="Learning rate for trainable vision-tower parameters.",
    )
    text_lr: Annotated[PositiveFloat, Tunable(1e-6, 1e-3, scale="log")] = Field(
        default=0.0001,
        description="Learning rate for trainable text-tower parameters.",
    )
    logit_lr: Annotated[
        PositiveFloat | None, Tunable(1e-6, 1e-3, scale="log", default_search=False)
    ] = Field(
        default=None,
        description="Learning rate for trainable logit calibration; null uses text_lr.",
    )
    weight_decay: Annotated[NonNegativeFloat, Tunable(1e-6, 0.1, scale="log")] = Field(
        default=0.0001,
        description="AdamW weight decay for parameters in decay groups.",
    )
    betas: tuple[AdamBeta, AdamBeta] = Field(default=(0.9, 0.95), description="AdamW beta coefficients.")
    eps: PositiveFloat = Field(default=0.000001, description="AdamW epsilon.")
    warmup_steps: Annotated[Count, Tunable(0, 1000, step=50)] = Field(
        default=100,
        description="Optimizer steps used for learning-rate warmup.",
    )
    scheduler: Annotated[SigLIP2LRScheduler, Tunable()] = Field(
        default=SigLIP2LRScheduler.COSINE,
        description="Learning-rate schedule applied after warmup.",
    )
    lr_pulse: SigLIP2LRPulseConfig | None = Field(
        default=None,
        description="Optional temporary learning-rate multiplier from start_step for steps optimizer steps; null disables it.",
    )


class SigLIP2TrainConfig(TrainConfig):
    """Paired image/text training, with optional metadata-aware SigLIP loss."""

    num_epochs: Annotated[Epochs, Tunable(1, 50, default_search=False)] = 10
    optim: SigLIP2OptimConfig = Field(
        default_factory=SigLIP2OptimConfig, description="AdamW learning rates and scheduling."
    )
    loss_type: SigLIP2LossType = Field(
        default=SigLIP2LossType.SIGLIP, description="Pairwise loss variant: siglip or clip."
    )
    siglip_loss_dist_impl: SigLIP2LossDistImpl = Field(
        default=SigLIP2LossDistImpl.GATHER,
        description="Distributed sigmoid-loss gather implementation.",
    )
    siglip_loss_mask_mode: SigLIP2LossMaskMode = Field(
        default=SigLIP2LossMaskMode.NONE,
        description="How SigLIP positives/negatives are masked or promoted from PAS metadata.",
    )
    compatible_positive_weight: NonNegativeFloat = Field(
        default=1.0,
        description="Weight applied to metadata-promoted positives.",
    )
    compatible_positive_normalization: SigLIP2PositiveNormalization = Field(
        default=SigLIP2PositiveNormalization.PER_QUERY,
        description="Normalization scope for promoted-positive weights.",
    )
    triplet_loss_weight: NonNegativeFloat = Field(
        default=0.0,
        description="Batch-hard triplet loss weight; 0 disables it.",
    )
    triplet_margin: NonNegativeFloat = Field(default=0.2, description="Triplet loss margin.")
    pa_loss_weight: Literal[0.0] | None = Field(
        default=None,
        description="PA-loss weight; unresolved placeholder (must stay null).",
    )
    pa_margin: NonNegativeFloat | None = Field(
        default=None,
        description="PA-loss margin; unresolved placeholder (null).",
    )
    pa_inverse_temperature: PositiveFloat | None = Field(
        default=None,
        description="PA-loss inverse temperature; unresolved placeholder (null).",
    )
    pa_top_ratio: PositiveFloat | None = Field(
        default=None, le=1, description="PA-loss top ratio; unresolved placeholder (null)."
    )
    logit_scale_min: float = Field(
        default=0.0, allow_inf_nan=False, description="Lower clamp for the learned logit scale."
    )
    logit_scale_max: float = Field(
        default=math.log(100), allow_inf_nan=False, description="Upper clamp for the learned logit scale."
    )
    precision: SigLIP2Precision = Field(
        default=SigLIP2Precision.FP32, description="Numerical precision for training."
    )
    grad_clip_norm: PositiveFloat | None = Field(
        default=None,
        description="Maximum gradient norm; null disables clipping.",
    )
    grad_checkpointing: bool = Field(
        default=False,
        description="Checkpoint transformer blocks to save memory.",
    )
    distributed_strategy: Literal["ddp"] = Field(
        default="ddp",
        description="Distributed strategy; only DDP is supported.",
    )
    pretrained_model_path: str | None = Field(
        default=None,
        description="Checkpoint to initialize training; null starts from the configured weights.",
    )
    val_check_interval: Positive | None = Field(
        default=None,
        description="Optimizer steps between extra validation runs; null disables step-based validation.",
    )
    accumulation_steps: Positive = Field(default=1, description="Microbatches per optimizer update.")


class SigLIP2LoRATargetConfig(LoRATargetConfig):
    """LoRA tower settings with SigLIP2's tuning candidates."""

    num_last_blocks: Annotated[LoRABlocks, Tunable(1, 12, default_search=False)] = 3
    rank: Annotated[LoRARank, Tunable(choices=(4, 8, 16, 32), default_search=False)] = 8
    alpha: Annotated[LoRAAlpha, Tunable(choices=(8.0, 16.0, 32.0, 64.0), default_search=False)] = 16
    dropout: Annotated[LoRADropout, Tunable(0.0, 0.2, default_search=False)] = 0.05


class SigLIP2PEFTConfig(Document):
    """Optional per-tower LoRA/full/frozen training policy."""

    enabled: bool = Field(default=False, description="Enable parameter-efficient fine-tuning.")
    method: Literal["lora"] = Field(default="lora", description="Adapter method; only LoRA is supported.")
    train_logit_calibration: bool = Field(
        default=True,
        description="Train the logit scale/bias calibration alongside the towers.",
    )
    vision: SigLIP2LoRATargetConfig = Field(
        default_factory=SigLIP2LoRATargetConfig, description="Vision-tower PEFT policy."
    )
    text: SigLIP2LoRATargetConfig = Field(
        default_factory=SigLIP2LoRATargetConfig, description="Text-tower PEFT policy."
    )


class SigLIP2RegularizationConfig(Document):
    """Preserve frozen-teacher embeddings and image/text similarities during tuning."""

    enabled: bool = Field(default=False, description="Enable frozen-teacher regularization losses.")
    embedding_mse_weight: NonNegativeFloat = Field(default=0.05, description="Teacher-embedding MSE weight.")
    cosine_weight: NonNegativeFloat = Field(default=0.05, description="Teacher-embedding cosine weight.")
    similarity_weight: NonNegativeFloat = Field(
        default=0.1,
        description="Teacher similarity-matching weight.",
    )
