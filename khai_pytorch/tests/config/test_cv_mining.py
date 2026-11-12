# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Shared mining contracts validate portable data without importing worker frameworks."""

import pytest

from khai.core.cv.config import load_model
from khai.core.cv.schema.methods.mining import UncertaintyPolicy
from khai_pytorch.config.models.siglip2.mining import SigLIP2PromptBank


def test_prompt_configuration_is_optional_and_independent():
    """Plain SigLIP2 and PAS share a nullable prompt bank without affecting normal operations."""
    bank = {
        "groups": [
            {"name": "color", "concepts": {"red": ["red", "red"], "blue": ["blue"]}, "semantics": "exclusive"}
        ],
        "uncertainty": {
            "temperature": 1.0,
            "entropy_weight": 0.5,
            "margin_weight": 0.5,
            "disagreement_weight": 0.0,
        },
        "view_names": [],
    }
    for model_id in ("siglip2", "siglip2-pas"):
        assert load_model(model_id)["mining"]["prompts"] is None
        configured = load_model(model_id, {"mining": {"prompts": bank}})
        parsed = SigLIP2PromptBank.parse(configured["mining"]["prompts"])
        assert parsed.groups[0].concepts["red"] == ["red"]
    with pytest.raises(ValueError, match="measured views"):
        SigLIP2PromptBank.parse(
            bank
            | {
                "uncertainty": dict(
                    temperature=1.0, entropy_weight=0.0, margin_weight=0.0, disagreement_weight=1.0
                )
            }
        )
    with pytest.raises(ValueError, match="sum to one"):
        UncertaintyPolicy.parse(
            dict(temperature=1.0, entropy_weight=1.0, margin_weight=1.0, disagreement_weight=0.0)
        )
