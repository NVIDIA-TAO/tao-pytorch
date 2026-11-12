# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Closed value sets shared by more than one model's configuration sections."""

from enum import Enum

from khai.core.cv.vocab import Name


class Device(Name):
    """Device used by the worker."""

    CPU = "cpu"
    CUDA = "cuda"


class CheckpointLoading(Name):
    """How a checkpoint's keys are matched when loading a model."""

    STRICT = "strict"
    COMPATIBLE = "compatible"


class CheckpointMode(Name):
    """Whether lower or higher metric values are better for ranked checkpoints."""

    MIN = "min"
    MAX = "max"


class IntervalUnit(Name):
    """Unit used for periodic checkpoint saves."""

    EPOCH = "epoch"
    STEP = "step"


class ImageChannels(int, Enum):
    """Image input channels: grayscale or RGB."""

    GRAYSCALE = 1
    RGB = 3


class ExportFormat(Name):
    """Model export format, subject to worker support."""

    ONNX = "onnx"
    XDL = "xdl"


class ModelDtype(Name):
    """Model weight precision."""

    FLOAT32 = "float32"
    BFLOAT16 = "bfloat16"
    FLOAT16 = "float16"


class TrtDataType(Name):
    """TensorRT floating-point precision."""

    FP32 = "fp32"
    FP16 = "fp16"
