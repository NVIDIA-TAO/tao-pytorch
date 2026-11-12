# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""SigLIP2 model sections."""

from typing import Annotated, Literal

from pydantic import ConfigDict, Field

from khai_pytorch.config.common.peft import (
    LoRAMergeTower,
)
from khai_pytorch.config.common.variants import ModelVariant, VariantRegistry
from khai.core.cv.schema.common import Document, Positive, Text


class SigLIP2Variant(ModelVariant):
    """A released SigLIP2 checkpoint: its source repository and patch size."""

    hf_repo: Text
    patch_size: Positive


SIGLIP2_VARIANTS = VariantRegistry(
    SigLIP2Variant(
        id="siglip2-so400m-patch16-naflex",
        hf_repo="google/siglip2-so400m-patch16-naflex",
        patch_size=16,
    ),
    SigLIP2Variant(
        id="siglip2-so400m-patch14-224",
        image_size=224,
        hf_repo="google/siglip2-so400m-patch14-224",
        patch_size=14,
    ),
    SigLIP2Variant(
        id="siglip2-so400m-patch14-384",
        image_size=384,
        hf_repo="google/siglip2-so400m-patch14-384",
        patch_size=14,
    ),
    SigLIP2Variant(
        id="siglip2-so400m-patch16-256",
        image_size=256,
        hf_repo="google/siglip2-so400m-patch16-256",
        patch_size=16,
    ),
    SigLIP2Variant(
        id="siglip2-so400m-patch16-384",
        image_size=384,
        hf_repo="google/siglip2-so400m-patch16-384",
        patch_size=16,
    ),
    SigLIP2Variant(
        id="siglip2-so400m-patch16-512",
        image_size=512,
        hf_repo="google/siglip2-so400m-patch16-512",
        patch_size=16,
    ),
    SigLIP2Variant(
        id="siglip2-g-384",
        image_size=384,
        hf_repo="google/siglip2-giant-opt-patch16-384",
        patch_size=16,
    ),
    SigLIP2Variant(
        id="siglip2-base-patch16-224",
        image_size=224,
        hf_repo="google/siglip2-base-patch16-224",
        patch_size=16,
    ),
    SigLIP2Variant(
        id="siglip2-base-patch16-256",
        image_size=256,
        hf_repo="google/siglip2-base-patch16-256",
        patch_size=16,
    ),
    SigLIP2Variant(
        id="siglip2-base-patch16-384",
        image_size=384,
        hf_repo="google/siglip2-base-patch16-384",
        patch_size=16,
    ),
    SigLIP2Variant(
        id="siglip2-base-patch16-512",
        image_size=512,
        hf_repo="google/siglip2-base-patch16-512",
        patch_size=16,
    ),
)


SigLIP2VariantId = Annotated[str, SIGLIP2_VARIANTS]


class SigLIP2LoRAMergeConfig(Document):
    """At least one tower must specify its original adapter rank and scale."""

    model_config = ConfigDict(
        json_schema_extra={
            "anyOf": [
                {"required": ["vision"], "properties": {"vision": {"type": "object"}}},
                {"required": ["text"], "properties": {"text": {"type": "object"}}},
            ]
        }
    )
    vision: LoRAMergeTower | None = Field(
        default=None,
        description="Vision tower's original adapter rank/scale; null if the tower was not adapted.",
    )
    text: LoRAMergeTower | None = Field(
        default=None,
        description="Text tower's original adapter rank/scale; null if the tower was not adapted.",
    )


class SigLIP2ModelConfig(Document):
    """Staged SigLIP2 architecture and encoder initialization."""

    variant: SigLIP2VariantId = Field(
        default="siglip2-base-patch16-224",
        description="SigLIP2 release variant matching the staged snapshot and checkpoint.",
    )
    snapshot: Text | None = Field(
        default=None,
        description="Staged Hugging Face snapshot directory containing config.json; required before "
        "execution.",
    )
    adaptor_name: Literal["siglip2"] | None = Field(
        default=None,
        description="Backbone adaptor name for the staged checkpoint; null uses the variant architecture.",
    )
    freeze_vision_encoder: bool = Field(
        default=False,
        description="Freeze vision-tower parameters during training.",
    )
    freeze_text_encoder: bool = Field(
        default=False,
        description="Freeze text-tower parameters during training.",
    )
    image_size: Positive = Field(
        default=224,
        description="Input image side in pixels; for fixed-resolution variants it must match "
        "the staged snapshot (checked by the worker).",
    )
    text_max_length: Positive = Field(default=64, description="Maximum caption token length.")
    init_logit_scale: float | None = Field(
        default=None,
        allow_inf_nan=False,
        description="Initial logit scale; null keeps the checkpoint's value.",
    )
    init_logit_bias: float | None = Field(
        default=None,
        allow_inf_nan=False,
        description="Initial logit bias; null keeps the checkpoint's value.",
    )
    canonicalize_text: bool = Field(
        default=False,
        description="Canonicalize caption text before tokenization.",
    )
    lora: SigLIP2LoRAMergeConfig | None = Field(
        default=None,
        description="Original rank/scale of an unmerged TAO LoRA checkpoint; null when not merging adapters.",
    )
