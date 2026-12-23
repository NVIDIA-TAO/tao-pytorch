# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""SigLIP2 deploy sections: the ONNX export. The engine build's settings are the deploy stack's."""

from typing import Literal

from pydantic import Field

from khai_pytorch.config.common.common_config import ExportConfig
from khai.core.cv.api import Name


class SigLIP2EncoderType(Name):
    """Exported encoder layout."""

    COMBINED = "combined"
    SEPARATE = "separate"


class SigLIP2ExportConfig(ExportConfig):
    """Fixed-resolution ONNX export of combined or separate encoders."""

    encoder_type: SigLIP2EncoderType = Field(
        default=SigLIP2EncoderType.COMBINED,
        description="Export one combined encoder or separate vision/text encoders.",
    )
    input_height: int = Field(
        default=224, ge=1, description="Input image height in pixels for fixed-resolution export."
    )
    input_width: int = Field(
        default=224, ge=1, description="Input image width in pixels for fixed-resolution export."
    )
    opset_version: int = Field(
        default=17, ge=14, description="ONNX operator-set version; SigLIP2 requires at least 14."
    )
    export_format: Literal["onnx"] = Field(default="onnx", description="SigLIP2 exports ONNX models.")
