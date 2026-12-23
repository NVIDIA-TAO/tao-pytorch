# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Annotated field types shared by model configuration sections."""

from typing import Annotated

from pydantic import Field, FiniteFloat

from khai.core.cv.api import Tunable
from khai.core.cv.api import Fraction, NonNegativeFloat, Positive, PositiveFloat

__all__ = [
    "AdamBeta",
    "Epochs",
    "HFlipProbability",
    "ImageSide",
    "LearningRate",
    "RGBMean",
    "RGBStd",
    "Seed",
    "TrainBatchSize",
    "Tunable",
    "WeightDecay",
]

AdamBeta = Annotated[float, Field(ge=0, lt=1)]
"""One Adam optimizer beta coefficient."""

ImageSide = Annotated[int, Field(ge=32)]
"""One image dimension in pixels."""

Seed = Annotated[int, Field(description="Random seed for model initialization and training.")]

Epochs = Annotated[Positive, Field(description="Number of training epochs, subject to the job budget.")]

TrainBatchSize = Annotated[Positive, Field(description="Samples per training batch.")]

LearningRate = Annotated[PositiveFloat, Field(description="Optimizer learning rate.")]

WeightDecay = Annotated[NonNegativeFloat, Field(description="Optimizer weight decay.")]

HFlipProbability = Annotated[Fraction, Field(description="Horizontal-flip probability.")]

RGBMean = Annotated[
    tuple[FiniteFloat, FiniteFloat, FiniteFloat],
    Field(description="RGB channel means used to normalize images."),
]

RGBStd = Annotated[
    tuple[PositiveFloat, PositiveFloat, PositiveFloat],
    Field(description="Positive RGB channel standard deviations."),
]
