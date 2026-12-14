# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""BOP scene and mesh locations within the training dataset."""

from khai.core.cv.schema.common import Document, Text
from pydantic import Field


class FoundationPoseDatasetConfig(Document):
    """Directory names beneath the input BOP dataset root."""

    split: Text = Field(default="train_pbr", description="Scene split relative to the BOP dataset root.")
    validation_split: Text | None = Field(
        default=None, description="Scene split under the validation root. Null uses the training split name."
    )
    models_dir: Text = Field(default="models", description="Object meshes relative to the BOP dataset root.")
