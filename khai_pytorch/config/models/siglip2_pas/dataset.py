# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""SigLIP2-PAS dataset sections."""

from pydantic import Field

from khai_pytorch.config.models.siglip2.dataset import (
    SigLIP2DatasetConfig,
    SigLIP2MetadataMatchMode,
    SigLIP2TrainDataConfig,
    SigLIP2ValDataConfig,
)


class SigLIP2PasTrainDataConfig(SigLIP2TrainDataConfig):
    """PAS training requires paired attribute/accessory metadata."""

    include_attribute_metadata: bool = Field(
        default=True,
        description="Load PAS attribute/accessory metadata with each sample; required by "
        "metadata-aware loss modes.",
    )


class SigLIP2PasValDataConfig(SigLIP2ValDataConfig):
    """PAS validates relevance using attributes and accessory subsets."""

    metadata_match_eval: bool = Field(
        default=True,
        description="Evaluate relevance using PAS metadata instead of paired captions.",
    )
    metadata_match_mode: SigLIP2MetadataMatchMode = Field(
        default=SigLIP2MetadataMatchMode.SCALAR_PLUS_ACCESSORIES,
        description="PAS metadata dimensions deciding relevance when metadata_match_eval is on.",
    )


class SigLIP2PasDatasetConfig(SigLIP2DatasetConfig):
    """PAS uses the same loaders with metadata-aware defaults."""

    train: SigLIP2PasTrainDataConfig = Field(
        default_factory=SigLIP2PasTrainDataConfig, description="Training split and sampling."
    )
    val: SigLIP2PasValDataConfig = Field(
        default_factory=SigLIP2PasValDataConfig, description="Validation split."
    )
