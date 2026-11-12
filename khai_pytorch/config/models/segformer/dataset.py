# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""SegFormer dataset sections."""

from pydantic import Field, FiniteFloat

from khai_pytorch.config.common.fields import HFlipProbability
from khai.core.cv.schema.common import Document, Fraction, NonNegativeFloat, PositiveFloat


class SegFormerFlipConfig(Document):
    """Independent horizontal and vertical image/mask flips."""

    enable: bool = Field(default=True, description="Apply horizontal and vertical flips.")
    hflip_probability: HFlipProbability = 0.5
    vflip_probability: Fraction = Field(default=0.5, description="Vertical-flip probability.")


class SegFormerRotateConfig(Document):
    """Random rotation of the image and segmentation mask."""

    enable: bool = Field(default=True, description="Apply random rotation.")
    rotate_probability: Fraction = Field(default=0.5, description="Rotation probability.")
    angle_list: tuple[FiniteFloat, ...] = Field(
        default=(90, 180, 270),
        min_length=1,
        description="Candidate rotation angles in degrees.",
    )


class SegFormerColorConfig(Document):
    """Color-jitter magnitudes; hue follows torchvision's maximum of one half."""

    enable: bool = Field(default=True, description="Apply color jitter.")
    brightness: NonNegativeFloat = Field(default=0.3, description="Brightness jitter magnitude.")
    contrast: NonNegativeFloat = Field(default=0.3, description="Contrast jitter magnitude.")
    saturation: NonNegativeFloat = Field(default=0.3, description="Saturation jitter magnitude.")
    hue: float = Field(
        default=0.3,
        ge=0,
        le=0.5,
        description="Hue jitter magnitude; torchvision caps it at one half.",
    )


class SegFormerScaleCropConfig(Document):
    """Resize and crop augmentation; scale bounds must be ordered."""

    enable: bool = Field(default=True, description="Apply the scale-then-crop augmentation.")
    scale_range: tuple[PositiveFloat, PositiveFloat] = Field(
        default=(1, 1.2),
        description="Minimum and maximum rescale factors.",
    )


class SegFormerAugmentationConfig(Document):
    """Supported image/mask transforms used by the worker."""

    random_flip: SegFormerFlipConfig = Field(
        default_factory=SegFormerFlipConfig,
        description="Horizontal and vertical flip augmentation.",
    )
    random_rotate: SegFormerRotateConfig = Field(
        default_factory=SegFormerRotateConfig,
        description="Rotation augmentation settings.",
    )
    random_color: SegFormerColorConfig = Field(
        default_factory=SegFormerColorConfig,
        description="Color-jitter magnitudes and enable switch.",
    )
    with_scale_random_crop: SegFormerScaleCropConfig = Field(
        default_factory=SegFormerScaleCropConfig,
        description="Rescale-then-crop augmentation.",
    )
    with_random_blur: bool = Field(default=True, description="Apply a random Gaussian blur.")
    with_random_crop: bool = Field(default=True, description="Apply a random resized crop.")
    random_crop_scale: tuple[PositiveFloat, PositiveFloat] = Field(
        default=(0.8, 1.2),
        description="Crop-area scale range for the random resized crop.",
    )
