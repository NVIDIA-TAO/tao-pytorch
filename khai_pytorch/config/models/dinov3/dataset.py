# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""DINOv3 dataset sections."""

from pydantic import Field

from khai_pytorch.config.common.fields import HFlipProbability
from khai.core.cv.schema.common import Document, PositiveFloat


class DINOv3AugmentationConfig(Document):
    """Image crops and horizontal flips for identity-based contrastive training."""

    min_scale: PositiveFloat = Field(default=0.6, le=1, description="Minimum random crop area fraction.")
    hflip_probability: HFlipProbability = 0.5
