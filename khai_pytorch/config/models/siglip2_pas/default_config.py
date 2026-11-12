# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""PAS specializes SigLIP2 experiment defaults without duplicating its schema."""

from pydantic import Field

from khai_pytorch.config.models.siglip2.default_config import (
    ExperimentConfig as SigLIP2ExperimentConfig,
)
from khai_pytorch.config.models.siglip2_pas.dataset import SigLIP2PasDatasetConfig
from khai_pytorch.config.models.siglip2_pas.train import SigLIP2PasTrainConfig
from khai.core.cv.vocab import Name


class SigLIP2PasModelName(Name):
    """Experiment model identifier for the PAS runtime."""

    SIGLIP2_PAS = "siglip2-pas"
    SIGLIP2 = "siglip2"
    CLIP = "clip"


class ExperimentConfig(SigLIP2ExperimentConfig):
    """PAS experiment on the base SigLIP2 runtime."""

    model_name: SigLIP2PasModelName = Field(
        default=SigLIP2PasModelName.SIGLIP2_PAS, description="Model family the experiment runs."
    )
    train: SigLIP2PasTrainConfig = Field(
        default_factory=SigLIP2PasTrainConfig, description="Paired image/text training settings."
    )
    dataset: SigLIP2PasDatasetConfig = Field(
        default_factory=SigLIP2PasDatasetConfig, description="Training/validation splits and preprocessing."
    )
