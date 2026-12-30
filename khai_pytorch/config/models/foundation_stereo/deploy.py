# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""FoundationStereo deploy sections."""

from pydantic import Field

from khai_pytorch.config.common.common_config import ExportConfig
from khai_pytorch.config.common.fields import ImageSide


class FoundationStereoExportConfig(ExportConfig):
    """Fixed-resolution ONNX export of the stereo pair to a disparity map."""

    input_height: ImageSide = Field(
        default=480, multiple_of=32, description="Input image height in pixels; a multiple of 32."
    )
    input_width: ImageSide = Field(
        default=736, multiple_of=32, description="Input image width in pixels; a multiple of 32."
    )
    opset_version: int = Field(default=17, ge=16, description="ONNX operator-set version.")
    iters: int | None = Field(
        default=None, ge=1, description="Refinement iterations unrolled in the graph; null uses model.valid_iters."
    )
