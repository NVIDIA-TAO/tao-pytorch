# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""The built-in models' ``Tunable`` marks resolve to search domains; the search-space helpers check
spaces, overrides and trial configs against the real model schemas."""

import pytest

from khai.core.cv.config import model_schema
from khai.core.cv.config.tuning import (
    as_config,
    check_overrides,
    check_space,
    default_space,
    merge_space,
    trial_config,
    tunable_fields,
)
from khai.core.cv.schema.common import HyperparameterSpace, ParamRange

MODELS = ("dinov3", "mask-grounding-dino", "oneformer", "segformer", "siglip2", "siglip2-pas")


@pytest.mark.parametrize("model_id", MODELS)
def test_every_builtin_models_domains_resolve(model_id):
    fields = tunable_fields(model_schema(model_id))
    assert fields
    # epoch-like tunables are operator settings, outside the model's default search
    epoch_like = [path for path in fields if path.rsplit(".", 1)[-1] in ("epochs", "num_epochs")]
    assert all(fields[path].default_search is False for path in epoch_like)


def test_the_siglip2_domains():
    fields = tunable_fields(model_schema("siglip2"))
    expected = {
        "train.optim.vision_lr": ("number", 1e-6, 1e-3, "log", True),
        "train.optim.text_lr": ("number", 1e-6, 1e-3, "log", True),
        "train.optim.weight_decay": ("number", 1e-6, 0.1, "log", True),
        "train.optim.logit_lr": ("number", 1e-6, 1e-3, "log", False),
        "train.optim.warmup_steps": ("integer", 0.0, 1000.0, "linear", True),
        "train.num_epochs": ("integer", 1.0, 50.0, "linear", False),
        "peft.vision.num_last_blocks": ("integer", 1.0, 12.0, "linear", False),
        "peft.vision.dropout": ("number", 0.0, 0.2, "linear", False),
    }
    for path, (json_type, low, high, scale, default_search) in expected.items():
        domain = fields[path]
        assert (domain.json_type, domain.low, domain.high, domain.scale) == (
            json_type,
            low,
            high,
            scale,
        )
        assert domain.default_search is default_search
    assert fields["train.optim.warmup_steps"].step == 50
    assert fields["train.optim.scheduler"].choices == ("cosine", "constant", "linear")
    for tower in ("vision", "text"):
        assert fields[f"peft.{tower}.rank"].choices == (4, 8, 16, 32)
        assert fields[f"peft.{tower}.alpha"].choices == (8.0, 16.0, 32.0, 64.0)


def test_mask_grounding_dinos_string_typed_rates_are_not_tunable():
    fields = tunable_fields(model_schema("mask-grounding-dino"))
    assert set(fields) == {"train.weight_decay"}


# ---- search spaces and trial configs ------------------------------------------------------------------
SIGLIP2 = model_schema("siglip2")


def test_the_default_space_holds_the_default_search_params_typed():
    space = default_space(SIGLIP2)
    params = space.params
    assert set(params) == {
        "train.optim.vision_lr",
        "train.optim.text_lr",
        "train.optim.weight_decay",
        "train.optim.warmup_steps",
        "train.optim.scheduler",
    }
    assert params["train.optim.vision_lr"].type == "number"
    assert params["train.optim.scheduler"].choices == ("cosine", "constant", "linear")
    assert params["train.optim.warmup_steps"].type == "integer"


def test_merge_space_adds_replaces_and_removes_only_tunable_paths():
    base = default_space(SIGLIP2)
    override = HyperparameterSpace.parse(
        {"params": {"train.optim.vision_lr": {"low": 1e-5, "high": 1e-4}}}
    )
    merged = merge_space(base, override, SIGLIP2)
    assert merged.params["train.optim.vision_lr"].high == 1e-4
    assert merged.params["train.optim.vision_lr"].type == "number"
    removed = merge_space(
        base,
        HyperparameterSpace.parse({"params": {"train.optim.scheduler": None}}),
        SIGLIP2,
    )
    assert "train.optim.scheduler" not in removed.params
    for bad in (
        {"params": {"train.optim.betas": {"low": 0, "high": 1}}},  # not tunable
        {"params": {"train.optim.vision_lr": {"low": 0, "high": 1}}},  # outside the field
        {"params": {path: None for path in base.params}},  # empties the space
    ):
        with pytest.raises(ValueError):
            merge_space(base, HyperparameterSpace.parse(bad), SIGLIP2)


def test_check_space_rejects_untunable_paths_and_invalid_ranges():
    with pytest.raises(ValueError, match="tunable"):
        check_space(
            HyperparameterSpace.parse({"params": {"train.lr": {"low": 0, "high": 1}}}), SIGLIP2
        )


def test_overrides_apply_to_tunable_fields_and_validate_values():
    assert check_overrides({"train.num_epochs": 5, "peft.vision.rank": 8}, SIGLIP2)
    for bad in (
        {"train.optim.betas": [0.9, 0.9]},  # not tunable
        {"train.num_epochs": 0},  # fails the field
        {"train.optim.scheduler": "step"},  # not an enum value
        {"train.optim.vision_lr": -1},  # fails the field
    ):
        with pytest.raises(ValueError):
            check_overrides(bad, SIGLIP2)


def test_as_config_nests_dot_paths():
    assert as_config({"train.num_epochs": 5, "peft.vision.rank": 8}) == {
        "train": {"num_epochs": 5},
        "peft": {"vision": {"rank": 8}},
    }


def test_trial_config_merges_and_validates_against_the_builtin_model():
    config = trial_config("siglip2", {}, {"train.num_epochs": 5, "train.optim.vision_lr": 1e-4})
    assert config["train"]["num_epochs"] == 5
    assert config["train"]["optim"]["vision_lr"] == 1e-4
    with pytest.raises(ValueError):
        trial_config("siglip2", {}, {"train.num_epochs": 0})
    with pytest.raises(ValueError):
        trial_config("siglip2", {}, {"train.optim.betas": [0.9, 0.9]})


def test_trial_config_validates_against_a_manifest_schema():
    manifest = {"defaults": {"train": {"num_epochs": 10}}, "config_schema": SIGLIP2}
    config = trial_config(manifest, {}, {"train.num_epochs": 3})
    assert config["train"]["num_epochs"] == 3
    with pytest.raises(ValueError):
        trial_config(manifest, {}, {"train.num_epochs": "many"})


def test_a_param_range_needs_bounds_or_choices():
    with pytest.raises(ValueError, match="low and high"):
        ParamRange(low=0)
    with pytest.raises(ValueError):
        ParamRange()
    ParamRange(low=1e-6, high=1e-3, scale="log")
    ParamRange(choices=(1, 2))
    with pytest.raises(ValueError):
        HyperparameterSpace.parse({"params": {}})
