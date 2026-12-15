# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""SigLIP2 dataset sections."""

from typing import Literal

from pydantic import Field

from khai.core.cv.schema.common import Count, Document, Fraction, Positive
from khai.core.cv.vocab import Name


class SigLIP2MetadataMatchMode(Name):
    """Which PAS metadata dimensions decide relevance."""

    SCALAR_ATTRIBUTES = "scalar_attributes"
    SCALAR_PLUS_ACCESSORIES = "scalar_plus_accessories"


class SigLIP2DataPathConfig(Document):
    """Local image/caption paths and optional aligned PAS metadata."""

    image_dir: str | None = Field(default=None, description="Directory of images for this dataset.")
    image_list_file: str | None = Field(
        default=None,
        description="List file selecting images; null uses every image found.",
    )
    caption_dir: str | None = Field(default=None, description="Directory of caption files.")
    caption_file_suffix: str = Field(default=".txt", description="Caption filename suffix.")
    train_pairs_file: str | None = Field(
        default=None,
        description="Explicit image/caption pairs file; null pairs by filename.",
    )
    attribute_pairs_file: str | None = Field(
        default=None,
        description="PAS attribute/accessory pairs file; null disables explicit pairing.",
    )


class SigLIP2WDSConfig(Document):
    """Reserved shard settings; the current runtime accepts custom datasets only."""

    root_dir: str | None = Field(
        default=None,
        description="WebDataset shard root; not read by the current worker (custom datasets only).",
    )
    shard_list_file: str | None = Field(
        default=None,
        description="WebDataset shard list file; not read by the current worker.",
    )
    samples_per_shard: Positive = Field(
        default=10000,
        description="Samples per shard; not read by the current worker.",
    )


class SigLIP2DataLoaderConfig(Document):
    """Local dataset selection and batch loading."""

    datasets: list[SigLIP2DataPathConfig] = Field(
        default_factory=list, description="Image/caption datasets combined for the split."
    )
    batch_size: Positive = Field(default=16, description="Samples per batch.")
    num_workers: Count = Field(default=8, description="Data-loader worker processes.")


class SigLIP2TrainDataConfig(SigLIP2DataLoaderConfig):
    """Training data and optional caption-aware sampling."""

    dataset_type: Literal["custom"] = Field(
        default="custom",
        description="Training dataset layout; currently only custom image/caption data is supported.",
    )
    wds: SigLIP2WDSConfig = Field(
        default_factory=SigLIP2WDSConfig,
        description="WebDataset settings; reserved, the current runtime accepts custom datasets only.",
    )
    balance_query_types: bool = Field(
        default=False,
        description="Balance training batches across query types.",
    )
    unique_caption_per_batch: bool = Field(
        default=False,
        description="Sample each caption at most once per batch.",
    )
    include_attribute_metadata: bool = Field(
        default=False,
        description="Load PAS attribute/accessory metadata with each sample; required by "
        "metadata-aware loss modes.",
    )


class SigLIP2ValDataConfig(SigLIP2DataLoaderConfig):
    """Validation data and relevance matching policy."""

    metadata_match_eval: bool = Field(
        default=False,
        description="Evaluate relevance using PAS metadata instead of paired captions.",
    )
    metadata_match_mode: SigLIP2MetadataMatchMode = Field(
        default=SigLIP2MetadataMatchMode.SCALAR_ATTRIBUTES,
        description="PAS metadata dimensions deciding relevance when metadata_match_eval is on.",
    )


class SigLIP2AugmentationConfig(Document):
    """Crop on/off and scale, horizontal-flip probability, color-jitter probability/magnitudes and grayscale probability."""

    enabled: bool = Field(
        default=True,
        description="Apply the crop/color augmentation to training images; off feeds them to the processor as is.",
    )
    crop: bool = Field(
        default=True,
        description="Apply the random resized crop; off keeps the full frame (the colour, flip and grayscale steps still apply).",
    )
    scale: tuple[Fraction, Fraction] = Field(default=(0.4, 1.0), description="Random crop scale range; unused when crop is off.")
    color_jitter: tuple[Fraction, Fraction, Fraction, Fraction, Fraction] = Field(
        default=(0.8, 0.32, 0.32, 0.32, 0.08),
        description="Color-jitter magnitudes and application probability.",
    )
    horizontal_flip: Fraction = Field(default=0.0, description="Random horizontal flip probability; 0 disables the flip.")
    grayscale: Fraction = Field(default=0.2, description="Random grayscale probability.")


class SigLIP2DatasetConfig(Document):
    """Training/validation splits and reproducible preprocessing."""

    train: SigLIP2TrainDataConfig = Field(
        default_factory=SigLIP2TrainDataConfig, description="Training split and sampling."
    )
    val: SigLIP2ValDataConfig = Field(default_factory=SigLIP2ValDataConfig, description="Validation split.")
    augmentation: SigLIP2AugmentationConfig = Field(
        default_factory=SigLIP2AugmentationConfig, description="Crop and color augmentation settings."
    )
    pin_memory: bool = Field(default=True, description="Pin data-loader memory for faster device transfer.")
    seed: Count = Field(default=42, description="Random seed for sampling and augmentation.")
