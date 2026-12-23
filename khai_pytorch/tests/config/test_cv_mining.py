# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Shared mining contracts validate portable data without importing worker frameworks."""

import pytest
from khai.core.cv.config import load_model
from khai.core.errors import ValidationError
from khai_pytorch.config.common.scoring import UncertaintyPolicy
from khai_pytorch.config.models.siglip2.scoring import SigLIP2PromptBank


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
        assert load_model(model_id)["scoring"]["prompts"] is None
        configured = load_model(model_id, {"scoring": {"prompts": bank}})
        parsed = SigLIP2PromptBank.parse(configured["scoring"]["prompts"])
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


def test_a_stored_mining_section_loads_as_scoring():
    """A config written while the section was ``mining`` upgrades: ``mining`` maps to ``scoring``
    and carrying both is refused.
    """
    bank = {"prompts": None}
    for model_id in ("siglip2", "siglip2-pas"):
        upgraded = load_model(model_id, {"mining": bank})
        assert "mining" not in upgraded
        assert upgraded["scoring"]["prompts"] is None
        upgraded = load_model(model_id, {"mining": {"prompts": {"groups": [
            {"name": "a", "concepts": {"x": ["x"], "y": ["y"]}, "semantics": "exclusive"}],
            "uncertainty": {"temperature": 1.0, "entropy_weight": 1.0,
                            "margin_weight": 0.0, "disagreement_weight": 0.0},
            "view_names": []}}})
        assert upgraded["scoring"]["prompts"]["groups"][0]["name"] == "a"
        with pytest.raises(ValidationError, match="both mining and scoring"):
            load_model(model_id, {"mining": bank, "scoring": bank})
