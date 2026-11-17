# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Typed model configs preserve worker recipes and reject invalid settings before execution."""

import builtins
import json
import keyword
from pathlib import Path

import pytest
from pydantic import BaseModel, ValidationError

from khai.core.cv.config import config_dirs, load_model, model_schema
from khai.core.cv.config.models import loader

MODELS = ("dinov3", "segformer", "oneformer", "mask-grounding-dino")


def _module(model_id):
    """Find one model's typed configuration module through the loader's id convention."""
    return loader._configuration(model_id)


def _assert_preserved(expected, actual):
    """Compare the previous worker contract recursively while permitting explicit new defaults."""
    for key, value in expected.items():
        assert key in actual
        if isinstance(value, dict):
            _assert_preserved(value, actual[key])
        else:
            assert actual[key] == value, key


@pytest.mark.parametrize("model_id", MODELS)
def test_existing_worker_defaults_are_preserved(model_id):
    """Migration must retain the original numerical recipe and worker-facing key names."""
    before = json.loads((Path(__file__).parents[1] / "fixtures/cv_model_defaults.json").read_text())
    _assert_preserved(before[model_id], load_model(model_id))


@pytest.mark.parametrize("model_id", (*MODELS, "siglip2", "siglip2-pas"))
def test_all_models_share_the_typed_configuration_layout(model_id):
    """Every model exposes one typed experiment with generated defaults/schema and a YAML recipe
    (siglip2-pas: khai's built-in models package; the others: this repository's)."""
    module = _module(model_id)
    assert issubclass(module.ExperimentConfig, BaseModel)
    assert model_schema(model_id) == module.ExperimentConfig.model_json_schema()
    directory = Path(module.__file__).resolve().parent
    assert directory.name == model_id.replace("-", "_")
    assert directory.parent in config_dirs()
    expected = {
        "__init__.py",
        "default_config.py",
        "model.py",
        "dataset.py",
        "train.py",
        "deploy.py",
    }
    if model_id == "siglip2":
        expected.add("mining.py")
    assert {path.name for path in directory.glob("*.py")} == expected
    assert (directory / "experiment.yaml").is_file()


@pytest.mark.parametrize("model_id", (*MODELS, "siglip2", "siglip2-pas"))
def test_config_fields_avoid_python_keywords_and_builtins(model_id):
    """Published field names remain descriptive without reusing Python's reserved or built-in names."""
    schema = model_schema(model_id)
    reserved = set(vars(builtins)) | set(keyword.kwlist)
    for definition in (schema, *schema.get("$defs", {}).values()):
        assert not reserved.intersection(definition.get("properties", {}))


@pytest.mark.parametrize("model_id", MODELS)
def test_typed_defaults_and_caller_overrides_are_independent(model_id):
    """Nested mutable configuration values never leak between instances or load calls."""
    module = _module(model_id)
    initial = module.ExperimentConfig()
    initial.task_options["custom"] = True
    assert module.ExperimentConfig().task_options == {}
    configured = load_model(model_id, {"device": "cpu", "seed": 17, "task_options": {"custom": True}})
    assert configured["seed"] == 17
    assert configured["task_options"] == {"custom": True}
    configured["model"].clear()
    assert load_model(model_id)["model"]


@pytest.mark.parametrize("model_id", MODELS)
def test_yaml_recipe_can_override_python_defaults_before_caller_values(model_id, tmp_path, monkeypatch):
    """All four migrated configs retain Python -> YAML -> caller precedence."""
    module = _module(model_id)
    (tmp_path / "experiment.yaml").write_text("seed: 9\n")
    monkeypatch.setattr(module, "__file__", str(tmp_path / "default_config.py"))
    loader._recipe.cache_clear()
    try:
        assert load_model(model_id)["seed"] == 9
        assert load_model(model_id, {"seed": 11})["seed"] == 11
    finally:
        loader._recipe.cache_clear()


@pytest.mark.parametrize(
    "model_id,overrides",
    [
        ("dinov3", {"train": {"batch_size": 1}}),
        ("dinov3", {"train": {"lr": -1}}),
        ("dinov3", {"train": {"temperature": 0}}),
        ("dinov3", {"train": {"augmentation": {"hflip_probability": 1.1}}}),
        ("dinov3", {"std": [1, 0, 1]}),
        ("segformer", {"model": {"freeze_backbone": "false"}}),
        ("segformer", {"train": {"betas": [0.9, 1.0]}}),
        ("segformer", {"augmentation": {"random_color": {"hue": 0.6}}}),
        ("segformer", {"augmentation": {"random_rotate": {"angle_list": []}}}),
        ("segformer", {"augmentation": {"random_crop_scale": [0, 1]}}),
        ("segformer", {"augmentation": {"typo": True}}),
        ("oneformer", {"model": {"backbone": {"swin": {"depths": [2, 2, 2]}}}}),
        ("oneformer", {"model": {"one_former": {"dropout": -1}}}),
        ("oneformer", {"model": {"sem_seg_head": {"num_classes": 0}}}),
        ("oneformer", {"dataset": {"pixel_std": [1, -1, 1]}}),
        ("oneformer", {"dataset": {"typo": True}}),
        ("mask-grounding-dino", {"model": {"nheads": 0}}),
        ("mask-grounding-dino", {"model": {"typo": True}}),
        ("mask-grounding-dino", {"model": {"pre_norm": True}}),
        ("mask-grounding-dino", {"train_env": {"KHAI_DEFT_LEARNING_RATE": "0"}}),
        ("mask-grounding-dino", {"train_env": {"KHAI_DEFT_EPOCHS": 2}}),
        ("mask-grounding-dino", {"train": {"matcher": {"cost_bbox": -1}}}),
        ("mask-grounding-dino", {"train": {"loss_weights": {"loss_mask": -1}}}),
    ],
)
def test_nested_invalid_values_fail_in_python_and_generated_schema(model_id, overrides):
    """Typed validation and the public schema resolver both reject invalid worker settings."""
    with pytest.raises((ValueError, ValidationError)):
        _module(model_id).ExperimentConfig.model_validate(overrides)
    with pytest.raises(ValueError):
        load_model(model_id, overrides)


@pytest.mark.parametrize("model_id", MODELS)
def test_unknown_top_level_keys_and_nonfinite_values_are_rejected(model_id):
    """Misspelled settings and non-JSON numbers cannot reach a worker."""
    with pytest.raises(ValueError):
        load_model(model_id, {"unknown": True})
    with pytest.raises(ValueError):
        load_model(model_id, {"train": {"weight_decay": float("inf")}})


@pytest.mark.parametrize("model_id", MODELS)
def test_tunable_fields_have_opt_in_metadata_and_descriptions(model_id):
    """A tuning consumer can discover supported candidates without marking hardware or assets."""
    schema = model_schema(model_id)
    # Mask Grounding DINO's rate fields are numbers typed as strings; its tunable field is weight_decay.
    key = "weight_decay" if model_id == "mask-grounding-dino" else "lr"
    definition = schema["properties"]["train"]["$ref"].rsplit("/", 1)[-1]
    fields = schema["$defs"][definition]["properties"]
    assert fields[key]["automl"]
    assert fields[key]["description"]
    assert "automl" not in schema["properties"]["device"]


def test_shared_field_aliases_keep_their_description_and_marker():
    """Overridden defaults still expose the shared field alias's description."""
    segformer = model_schema("segformer")
    root = segformer["properties"]
    assert root["seed"]["default"] == 1234
    assert root["seed"]["description"] == "Random seed for model initialization and training."
    train = segformer["$defs"]["SegFormerTrainConfig"]["properties"]
    assert train["lr"]["default"] == 0.00006
    assert train["lr"]["description"] == "Optimizer learning rate."
    assert train["lr"]["automl"]
    flip = segformer["$defs"]["SegFormerFlipConfig"]["properties"]
    assert flip["hflip_probability"]["description"] == "Horizontal-flip probability."


@pytest.mark.parametrize("model_id", (*MODELS, "siglip2", "siglip2-pas"))
def test_every_schema_property_carries_a_description(model_id):
    """Consumers can explain every setting; no property ships undocumented."""
    schema = model_schema(model_id)
    undocumented = [
        name
        for definition in (schema, *schema.get("$defs", {}).values())
        for name, value in definition.get("properties", {}).items()
        if not value.get("description")
    ]
    assert undocumented == []


def test_oneformer_stage_shapes_and_feature_levels():
    """Fixed-length stage lists reject wrong lengths; defaults serialize as JSON lists."""
    module = _module("oneformer")
    with pytest.raises(ValueError):
        load_model("oneformer", {"model": {"backbone": {"swin": {"depths": [2, 2, 6]}}}})
    with pytest.raises(ValueError):
        load_model("oneformer", {"model": {"backbone": {"swin": {"out_features": []}}}})
    with pytest.raises(ValueError):
        load_model("oneformer", {"model": {"backbone": {"swin": {"out_features": ["res1"]}}}})
    dumped = module.ExperimentConfig().model_dump(mode="json")
    assert dumped["model"]["backbone"]["swin"]["depths"] == [2, 2, 6, 2]
    assert dumped["model"]["backbone"]["swin"]["out_features"] == ["res2", "res3", "res4", "res5"]
    assert dumped["model"]["sem_seg_head"]["in_features"] == ["res3", "res4", "res5"]
    assert dumped["dataset"]["pixel_mean"] == [0.485, 0.456, 0.406]


def test_grounding_environment_aliases_and_explicit_constructor_defaults():
    """Python-friendly names serialize to unchanged worker keys; missing assets stay null."""
    module = _module("mask-grounding-dino")
    environment = module.MaskGroundingDinoTrainEnvironmentConfig(learning_rate="1e-5")
    assert environment.model_dump(by_alias=True)["KHAI_DEFT_LEARNING_RATE"] == "1e-5"
    configured = load_model(
        "mask-grounding-dino",
        {
            "model": {"text_encoder_type": "/staged/bert"},
            "train": {"matcher": {"focal_alpha": 0.3}, "loss_weights": {"loss_rela": 2}},
        },
    )
    assert configured["model"]["text_encoder_type"] == "/staged/bert"
    assert configured["model"]["activation_checkpoint"] is True
    assert configured["train"]["matcher"]["focal_alpha"] == 0.3
    assert configured["train"]["loss_weights"]["loss_rela"] == 2
    assert load_model("mask-grounding-dino")["model"]["text_encoder_type"] is None
    assert load_model("oneformer")["tokenizer"] is None
    assert (
        load_model("oneformer", {"model": {"sem_seg_head": {"norm": None}}})["model"]["sem_seg_head"]["norm"]
        is None
    )
