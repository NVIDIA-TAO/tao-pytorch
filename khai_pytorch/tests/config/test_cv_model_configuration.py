# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Selection metadata and runtime configuration remain independent and compatible."""

import yaml
from khai.core.cv.config import load_model, model_schema
from khai.core.cv.config.models import loader
from khai.core.cv.schema.packs import ModelMetadata
from khai_pytorch.config.models.siglip2 import default_config as image_config

MODELS = ["dinov3", "fast-foundation-stereo", "foundation-stereo", "foundationpose", "mask-grounding-dino", "oneformer", "segformer", "siglip2", "siglip2-pas"]


def test_catalog_contains_metadata_without_runtime_recipes(catalog_models):
    """Packaged selection facts contain no runtime configuration."""
    assert {row["id"] for row in catalog_models.values()} == set(MODELS)
    for row in catalog_models.values():
        assert "defaults" not in row and "config_schema" not in row
        ModelMetadata.check(row)


def test_python_then_yaml_then_caller_override_precedence(tmp_path, monkeypatch):
    """A recipe selects values over Python defaults; caller overrides take final precedence."""
    recipe = {
        "model": {"variant": "siglip2-g-384"},
        "train": {"num_epochs": 2},
        "dataset": {"train": {"batch_size": 16}},
    }
    (tmp_path / "experiment.yaml").write_text(yaml.safe_dump(recipe))
    monkeypatch.setattr(image_config, "__file__", str(tmp_path / "default_config.py"))
    loader._recipe.cache_clear()
    try:
        python_defaults = image_config.ExperimentConfig().model_dump(mode="json")
        assert python_defaults["model"]["variant"] == "siglip2-base-patch16-224"
        assert load_model("siglip2")["train"]["num_epochs"] == 2
        overrides = {"train": {"num_epochs": 5}}
        config = load_model("siglip2", overrides)
        assert config["model"]["variant"] == "siglip2-g-384"
        assert config["train"]["num_epochs"] == 5 and config["dataset"]["train"]["batch_size"] == 16
        assert config["train"]["optim"] == python_defaults["train"]["optim"]
        assert overrides == {"train": {"num_epochs": 5}}
    finally:
        loader._recipe.cache_clear()


def test_siglip2_variants_match_configured_release_choices(catalog_models):
    """The selectable variants agree with the releases accepted by each worker configuration."""
    for model_id in ("siglip2", "siglip2-pas"):
        allowed = model_schema(model_id)["$defs"]["SigLIP2ModelConfig"]["properties"]["variant"]["enum"]
        assert catalog_models[model_id.replace("-", "_")]["variants"] == allowed
    assert "text" not in load_model("siglip2")
    assert load_model("siglip2-pas")["model"]["text_max_length"] == 64
