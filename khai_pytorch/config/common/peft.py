# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Parameter-efficient fine-tuning building blocks shared across models."""

from typing import Annotated

from pydantic import Field

from khai.core.cv.schema.common import Count, Document, Fraction, Positive, PositiveFloat
from khai.core.cv.vocab import Name


class TowerMode(Name):
    """Per-tower training policy."""

    FROZEN = "frozen"
    FULL = "full"
    LORA = "lora"


LoRABlocks = Annotated[
    Count,
    Field(
        description="Final transformer blocks to train; 0 selects all, otherwise must fit the tower depth."
    ),
]

LoRARank = Annotated[
    Positive, Field(description="Rank of newly trained LoRA adapters; applies when tower mode is lora.")
]

LoRAAlpha = Annotated[
    PositiveFloat,
    Field(description="LoRA scaling numerator; the adapter contribution is scaled by alpha/rank."),
]

LoRADropout = Annotated[
    Fraction, Field(description="Dropout probability on the trainable LoRA adapter input.")
]


class LoRAMergeTower(Document):
    """Explicit rank and scale used to read an existing unmerged TAO checkpoint."""

    rank: Positive = Field(description="Original adapter rank of the unmerged TAO checkpoint.")
    alpha: PositiveFloat = Field(description="Original adapter scale of the unmerged TAO checkpoint.")


class LoRATargetConfig(Document):
    """One tower's trainable blocks and low-rank adapter parameters."""

    mode: TowerMode = Field(
        default=TowerMode.FROZEN,
        description="Tower training policy: frozen, full fine-tuning or LoRA adapters.",
    )
    enabled: bool | None = Field(
        default=None,
        description="Explicit tower trainability override; null derives it from mode.",
    )
    target_modules: tuple[str, ...] = Field(
        default=("q_proj", "k_proj", "v_proj", "out_proj"),
        description="Projection names receiving LoRA adapters.",
    )
    num_last_blocks: LoRABlocks = 3
    rank: LoRARank = 8
    alpha: LoRAAlpha = 16
    dropout: LoRADropout = 0.05
