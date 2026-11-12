# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Typed OneFormer semantic-segmentation configuration and generated validation schema."""

from pydantic import Field

from khai_pytorch.config.common.common_config import CheckpointLoadingConfig, RuntimeConfig
from khai_pytorch.config.common.fields import (
    Seed,
)
from khai_pytorch.config.models.oneformer.dataset import OneFormerDatasetConfig
from khai_pytorch.config.models.oneformer.model import OneFormerModelConfig
from khai_pytorch.config.models.oneformer.train import OneFormerTrainConfig
from khai.core.cv.vocab import Name


class OneFormerTaskPadding(Name):
    """Task-prompt padding token."""

    ZERO = "zero"
    EOS = "eos"


class ExperimentConfig(RuntimeConfig, CheckpointLoadingConfig):
    """OneFormer experiment with explicit optional local tokenizer assets."""

    seed: Seed = 123
    model: OneFormerModelConfig = Field(
        default_factory=OneFormerModelConfig, description="Backbone, decoder and text-encoder settings."
    )
    dataset: OneFormerDatasetConfig = Field(
        default_factory=OneFormerDatasetConfig,
        description="Image normalization, token lengths and resizing.",
    )
    train: OneFormerTrainConfig = Field(
        default_factory=OneFormerTrainConfig,
        description="AdamW fine-tuning settings.",
    )
    tokenizer: str | None = Field(
        default=None,
        description="Staged local CLIP tokenizer directory; required before execution.",
    )
    task_padding: OneFormerTaskPadding = Field(
        default=OneFormerTaskPadding.ZERO, description="Padding token used for task prompts."
    )
    class_names: list[str] | None = Field(
        default=None,
        description="Class names for contrastive supervision; null derives them from the class count.",
    )
