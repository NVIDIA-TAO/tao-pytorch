# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""PAS specializes SigLIP2 experiment defaults without duplicating its schema."""

from typing import Any

from khai.core.cv.api import Name
from pydantic import Field

from khai_pytorch.config.common.peft import LoRAMergeTower
from khai_pytorch.config.models.siglip2.default_config import (
    ExperimentConfig as SigLIP2ExperimentConfig,
)
from khai_pytorch.config.models.siglip2.deploy import SigLIP2ExportConfig
from khai_pytorch.config.models.siglip2.model import (
    SigLIP2LoRAMergeConfig,
    SigLIP2ModelConfig,
)
from khai_pytorch.config.models.siglip2_pas.dataset import SigLIP2PasDatasetConfig
from khai_pytorch.config.models.siglip2_pas.train import SigLIP2PasTrainConfig


class SigLIP2PasModelName(Name):
    """Experiment model identifier for the PAS runtime."""

    SIGLIP2_PAS = "siglip2-pas"
    SIGLIP2 = "siglip2"
    CLIP = "clip"


def tao_pas_model() -> SigLIP2ModelConfig:
    """The catalog checkpoint's model (the NVIDIA TAO SigLIP 2 PAS v2.0 teacher): the so400m patch16-256
    encoder at 256 px, read from its unmerged LoRA adapters (rank 64, alpha 128 in both towers)."""
    adapters = LoRAMergeTower(rank=64, alpha=128.0)
    return SigLIP2ModelConfig(
        variant="siglip2-so400m-patch16-256",
        image_size=256,
        lora=SigLIP2LoRAMergeConfig(vision=adapters, text=adapters),
    )


def tao_pas_export() -> SigLIP2ExportConfig:
    """Fixed-resolution export at the catalog checkpoint's input size (``tao_pas_model``'s
    ``image_size`` — 256 px, not the base recipe's 224)."""
    size = tao_pas_model().image_size
    return SigLIP2ExportConfig(input_height=size, input_width=size)


TRACE_DEPTH = 5  # ranked ids per query predict saves: the Astra gap analysis reads each query's ranking


class ExperimentConfig(SigLIP2ExperimentConfig):
    """PAS experiment on the base SigLIP2 runtime."""

    task_options: dict[str, Any] = Field(
        default_factory=lambda: {"trace_depth": TRACE_DEPTH},
        description="Scoring options for the bound task (embedding.retrieval.v1's options_schema).",
    )
    model: SigLIP2ModelConfig = Field(
        default_factory=tao_pas_model, description="The catalog checkpoint's architecture and adapters."
    )
    model_name: SigLIP2PasModelName = Field(
        default=SigLIP2PasModelName.SIGLIP2_PAS, description="Model family the experiment runs."
    )
    train: SigLIP2PasTrainConfig = Field(
        default_factory=SigLIP2PasTrainConfig, description="Paired image/text training settings."
    )
    dataset: SigLIP2PasDatasetConfig = Field(
        default_factory=SigLIP2PasDatasetConfig, description="Training/validation splits and preprocessing."
    )
    export: SigLIP2ExportConfig = Field(
        default_factory=tao_pas_export, description="Fixed-resolution ONNX export at the model's image size."
    )
