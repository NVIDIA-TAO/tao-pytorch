# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Typed SigLIP2 experiments built from shared operation defaults."""

from typing import Literal

from pydantic import Field

from khai_pytorch.config.common.common_config import (
    CommonExperimentConfig,
    EvaluateConfig,
    InferenceConfig,
    ModelDtypeConfig,
    TaskOptionsConfig,
)
from khai_pytorch.config.models.siglip2.dataset import SigLIP2DataLoaderConfig, SigLIP2DatasetConfig
from khai_pytorch.config.models.siglip2.deploy import SigLIP2ExportConfig, SigLIP2GenTrtEngineConfig
from khai_pytorch.config.models.siglip2.mining import SigLIP2MiningConfig
from khai_pytorch.config.models.siglip2.model import SigLIP2ModelConfig
from khai_pytorch.config.models.siglip2.train import (
    SigLIP2PEFTConfig,
    SigLIP2RegularizationConfig,
    SigLIP2TrainConfig,
)
from khai.core.cv.schema.common import Positive
from khai.core.cv.vocab import Name


class SigLIP2GroundTruthMode(Name):
    """Relevance matching used for retrieval evaluation."""

    PAIRED_CAPTION = "paired_caption"
    SCALAR_ATTRIBUTES = "scalar_attributes"
    SCALAR_PLUS_ACCESSORIES = "scalar_plus_accessories"


class SigLIP2ModelName(Name):
    """Experiment model identifier."""

    SIGLIP2 = "siglip2"
    CLIP = "clip"


class SigLIP2EvaluateConfig(EvaluateConfig, SigLIP2DataLoaderConfig):
    """Image/text retrieval evaluation with paired-caption or PAS relevance."""

    batch_size: Positive = Field(default=16, description="Samples per retrieval-evaluation batch.")
    text_file: str | None = Field(
        default=None,
        description="Independent query text file; null uses paired dataset captions.",
    )
    pas_ground_truth_mode: SigLIP2GroundTruthMode = Field(
        default=SigLIP2GroundTruthMode.PAIRED_CAPTION,
        description="Relevance matching against PAS metadata.",
    )


class SigLIP2InferenceConfig(InferenceConfig, SigLIP2DataLoaderConfig):
    """Image/text embedding and similarity inference."""

    batch_size: Positive = Field(default=16, description="Samples per embedding or similarity batch.")
    text_file: str | None = Field(
        default=None,
        description="Independent query text file; null uses paired dataset captions.",
    )


class ExperimentConfig(CommonExperimentConfig, TaskOptionsConfig, ModelDtypeConfig):
    """Complete SigLIP2 experiment; paths remain nullable until an operation runs."""

    schema_version: Literal[2] = Field(
        default=2,
        description="Experiment schema version; only 2 is supported.",
    )
    model_name: SigLIP2ModelName = Field(
        default=SigLIP2ModelName.SIGLIP2,
        description="Model family the experiment runs.",
    )
    encryption_key: None = Field(
        default=None,
        description="Checkpoint encryption key; encryption is not supported, must stay null.",
    )
    device: str = Field(
        default="cuda",
        pattern=r"^(cpu|cuda(?::[0-9]+)?)$",
        description="Training device: 'cpu', 'cuda' or 'cuda:N'.",
    )
    model: SigLIP2ModelConfig = Field(
        default_factory=SigLIP2ModelConfig,
        description="Backbone variant and encoder initialization settings.",
    )
    dataset: SigLIP2DatasetConfig = Field(
        default_factory=SigLIP2DatasetConfig, description="Training/validation splits and preprocessing."
    )
    train: SigLIP2TrainConfig = Field(
        default_factory=SigLIP2TrainConfig, description="Paired image/text training settings."
    )
    evaluate: SigLIP2EvaluateConfig = Field(
        default_factory=SigLIP2EvaluateConfig, description="Retrieval evaluation settings."
    )
    inference: SigLIP2InferenceConfig = Field(
        default_factory=SigLIP2InferenceConfig, description="Embedding and similarity inference settings."
    )
    mining: SigLIP2MiningConfig = Field(
        default_factory=SigLIP2MiningConfig, description="Optional image/text mining configuration."
    )
    peft: SigLIP2PEFTConfig = Field(
        default_factory=SigLIP2PEFTConfig, description="Per-tower LoRA/full/frozen training policy."
    )
    regularization: SigLIP2RegularizationConfig = Field(
        default_factory=SigLIP2RegularizationConfig, description="Frozen-teacher regularization settings."
    )
    export: SigLIP2ExportConfig = Field(
        default_factory=SigLIP2ExportConfig, description="Fixed-resolution ONNX export settings."
    )
    gen_trt_engine: SigLIP2GenTrtEngineConfig = Field(
        default_factory=SigLIP2GenTrtEngineConfig, description="TensorRT engine-build settings."
    )
