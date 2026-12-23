# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""What a model's mining-scoring configuration is built from: how a prompt group's predictions are
read (``PredictionSemantics``) and the weights of the acquisition uncertainty (``UncertaintyPolicy``).
"""

import math

from khai.core.cv.api import Document
from khai.core.cv.api import Name
from pydantic import Field, model_validator


class PredictionSemantics(Name):
    """Whether prediction concepts are exclusive or independently scored."""

    EXCLUSIVE = "exclusive"
    INDEPENDENT = "independent"


class UncertaintyPolicy(Document):
    """Explicit score temperature and convex weights; no worker-selected defaults."""

    temperature: float = Field(gt=0, allow_inf_nan=False, description="Logit temperature before scoring.")
    entropy_weight: float = Field(
        ge=0, le=1, allow_inf_nan=False, description="Weight of normalized prediction entropy."
    )
    margin_weight: float = Field(
        ge=0,
        le=1,
        allow_inf_nan=False,
        description="Weight of prediction ambiguity near the decision boundary.",
    )
    disagreement_weight: float = Field(
        ge=0,
        le=1,
        allow_inf_nan=False,
        description="Weight of measured disagreement across supplied image views.",
    )

    @model_validator(mode="after")
    def validate_weights(self) -> "UncertaintyPolicy":
        """Require uncertainty weights to sum to one."""
        if not math.isclose(self.entropy_weight + self.margin_weight + self.disagreement_weight, 1):
            raise ValueError("uncertainty weights must sum to one")
        return self
