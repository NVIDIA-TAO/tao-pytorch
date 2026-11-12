# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""DINOv3 model sections."""

from pydantic import Field

from khai.core.cv.schema.common import Document
from khai.core.cv.vocab import Name


class DINOv3Arch(Name):
    """DINOv3 backbone architecture matching a staged checkpoint."""

    VIT_S = "vit_s"
    VIT_S_PLUS = "vit_s_plus"
    VIT_B = "vit_b"
    VIT_L = "vit_l"
    VIT_H_PLUS = "vit_h_plus"
    VIT_7B = "vit_7b"


class DINOv3ModelConfig(Document):
    """DINOv3 vision-transformer architecture."""

    arch: DINOv3Arch = Field(
        default=DINOv3Arch.VIT_B,
        description="Backbone architecture matching the staged checkpoint.",
    )
