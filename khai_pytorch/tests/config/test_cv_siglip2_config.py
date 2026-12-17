# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""SigLIP2/PAS recipes and constraints come from the model configuration package."""

import subprocess
import sys
from copy import deepcopy
from pathlib import Path

import pytest
import yaml
from jsonschema import Draft202012Validator, ValidationError

from khai.core.cv.config import load_model, model_schema
from khai.core.cv.config.models import siglip2 as khai_siglip2
from khai.core.cv.config.models.siglip2.default_config import (
    ExperimentConfig as BuiltInSigLIP2Experiment,
)
from khai.core.cv.config.models.siglip2.model import SIGLIP2_VARIANTS as BUILT_IN_SIGLIP2_VARIANTS
from khai_pytorch.config.models import siglip2
from khai_pytorch.config.models.siglip2.default_config import ExperimentConfig
from khai_pytorch.config.models.siglip2.model import SIGLIP2_VARIANTS


def _packaged_yaml(package, name):
    """One YAML file of a model configuration package, parsed (comments dropped)."""
    return yaml.safe_load(Path(package.__file__).with_name(name).read_text(encoding="utf-8"))


def test_khai_siglip2_copy_matches_this_repository():
    """khai's built-in siglip2-pas extends khai's copy of siglip2's configuration
    (``khai/core/cv/config/models/siglip2``, not enabled there), while the SigLIP2 pack's ops read
    this repository's (the variants, the prompt bank, the mining settings): the sections, the
    catalog entry and the recipe stay identical until siglip2's own configuration moves to khai."""
    assert BuiltInSigLIP2Experiment.model_json_schema() == ExperimentConfig.model_json_schema()
    assert [variant.model_dump(mode="json") for variant in BUILT_IN_SIGLIP2_VARIANTS] == [
        variant.model_dump(mode="json") for variant in SIGLIP2_VARIANTS
    ]
    for name in ("catalog.yaml", "experiment.yaml"):
        assert _packaged_yaml(khai_siglip2, name) == _packaged_yaml(siglip2, name), name


@pytest.fixture
def manifest(catalog_manifests):
    """Read the composed PAS configuration exactly as hosts and workers discover it."""
    return catalog_manifests["siglip2_pas"]


def test_defaults_and_independent_model_registration(manifest, catalog_manifests):
    """PAS is executable through its own entry without changing the image recipe."""
    image = catalog_manifests["siglip2"]
    assert image["entry"] == "pack:SigLIP2Pack"
    assert manifest["entry"] == "pack:SigLIP2PasPack"
    assert manifest["id"] == "siglip2-pas"
    assert manifest["tasks"] == image["tasks"] == ["embedding.retrieval.v1"]
    assert set(manifest["operations"]) == {"predict", "evaluate", "train", "analyze", "embed", "mine", "infer", "export"}
    for value in (image, manifest):
        Draft202012Validator.check_schema(value["config_schema"])
        Draft202012Validator(value["config_schema"]).validate(value["defaults"])
    assert manifest["defaults"]["model"]["text_max_length"] == 64
    assert manifest["defaults"]["model"]["lora"] == {  # the catalog checkpoint's (TAO PAS v2.0) adapters
        "vision": {"rank": 64, "alpha": 128.0},
        "text": {"rank": 64, "alpha": 128.0},
    }
    assert image["defaults"]["model"]["lora"] is None  # plain SigLIP2 reads no adapters
    lora = manifest["defaults"]  # khai's default siglip2-pas preset: AS's TAO PAS LoRA recipe
    assert lora["peft"]["enabled"] is True
    assert lora["train"]["siglip_loss_mask_mode"] == "attribute_plus_accessory_match_positive"
    assert (lora["dataset"]["train"]["batch_size"], lora["train"]["accumulation_steps"]) == (64, 8)
    assert lora["train"]["num_epochs"] == 5
    assert lora["dataset"]["augmentation"]["enabled"] is False
    assert ExperimentConfig().model_dump(mode="json")["train"]["siglip_loss_mask_mode"] == "none"
    assert (
        image["config_schema"]["$defs"]["SigLIP2ModelConfig"]
        == manifest["config_schema"]["$defs"]["SigLIP2ModelConfig"]
    )


@pytest.mark.parametrize("model_id", ["siglip2", "siglip2-pas"])
def test_public_schema_preserves_inherited_automl_metadata(model_id):
    """Both model schemas describe tuning candidates without exposing checkpoint or PA placeholders."""
    schema = model_schema(model_id)
    definitions = schema["$defs"]
    train_type = schema["properties"]["train"]["$ref"].rsplit("/", 1)[-1]
    training = definitions[train_type]["properties"]
    assert training["num_epochs"]["automl"] == {
        "low": 1,
        "high": 50,
        "scale": "linear",
        "default_search": False,
    }
    assert training["num_gpus"]["description"]
    assert "automl" not in training["pa_loss_weight"]
    assert "automl" not in training["pa_margin"]

    optimizer = definitions["SigLIP2OptimConfig"]["properties"]
    for name in ("vision_lr", "text_lr", "logit_lr", "weight_decay", "warmup_steps", "scheduler"):
        assert optimizer[name]["automl"]
        assert optimizer[name]["description"]

    adapters = definitions["SigLIP2LoRATargetConfig"]["properties"]
    for name in ("rank", "alpha", "dropout", "num_last_blocks"):
        assert adapters[name]["automl"]
        assert adapters[name]["description"]
    checkpoint_adapters = definitions["LoRAMergeTower"]["properties"]
    assert "automl" not in checkpoint_adapters["rank"]
    assert "automl" not in checkpoint_adapters["alpha"]

    config = load_model(model_id)
    Draft202012Validator(schema).validate(config)
    assert "automl" not in config["train"]["optim"]
    assert "automl" not in config["peft"]["vision"]


@pytest.mark.parametrize("model_id", ["siglip2", "siglip2-pas"])
def test_descriptive_config_names_are_validated_and_serialized(model_id):
    """Both recipes accept the renamed fields and expose them in their generated schemas."""
    config = load_model(
        model_id,
        {
            "model": {"variant": "siglip2-g-384"},
            "dataset": {"train": {"dataset_type": "custom"}},
            "export": {"export_format": "onnx"},
        },
    )
    assert config["model"]["variant"] == "siglip2-g-384"
    assert config["model"]["snapshot"] is None
    assert config["dataset"]["train"]["dataset_type"] == "custom"
    assert config["export"]["export_format"] == "onnx"
    definitions = model_schema(model_id)["$defs"]
    train_definition = "SigLIP2PasTrainDataConfig" if model_id == "siglip2-pas" else "SigLIP2TrainDataConfig"
    for definition, old, new in (
        ("SigLIP2ModelConfig", "type", "variant"),
        (train_definition, "type", "dataset_type"),
        ("SigLIP2ExportConfig", "format", "export_format"),
    ):
        properties = definitions[definition]["properties"]
        assert old not in properties
        assert properties[new]["description"]


@pytest.mark.parametrize("model_id", ["siglip2", "siglip2-pas"])
@pytest.mark.parametrize(
    "overrides",
    [
        {"model": {"type": "siglip2-base-patch16-224"}},
        {"dataset": {"train": {"type": "custom"}}},
        {"export": {"format": "onnx"}},
        {"model": {"variant": "unknown"}},
        {"dataset": {"train": {"dataset_type": "unknown"}}},
        {"export": {"export_format": "xdl"}},
    ],
)
def test_old_config_names_and_unsupported_values_are_rejected(model_id, overrides):
    """Old keys cannot be silently ignored alongside defaults for their replacements."""
    with pytest.raises(ValueError):
        load_model(model_id, overrides)


@pytest.mark.parametrize(
    "change",
    [
        {"num_epochs": 0},
        {"num_gpus": True},
        {"accumulation_steps": "1"},
        {"optim": {"vision_lr": 0}},
        {"optim": {"text_lr": -1}},
        {"optim": {"logit_lr": True}},
        {"optim": {"weight_decay": -1}},
        {"optim": {"betas": [0.9]}},
        {"optim": {"betas": [0.9, 1]}},
        {"optim": {"eps": 0}},
        {"warmup_fraction": 1},
        {"grad_clip_norm": -1},
        {"train_text": "yes"},
        {"grad_checkpointing": 1},
        {"loss_type": "unknown"},
        {"train_vision": False, "train_text": False, "train_logits": False},
        {"unknown": 1},
    ],
)
def test_schema_rejects_invalid_training_values(manifest, change):
    """Numeric bounds, enums and cross-field constraints need no settings classes."""
    config = deepcopy(manifest["defaults"])
    config["train"].update(change)
    with pytest.raises(ValidationError):
        Draft202012Validator(manifest["config_schema"]).validate(config)


@pytest.mark.parametrize(
    "change",
    [
        {"schema_version": 3},
        {"schema_version": True},
        {"device": "mps"},
        {"device": "cuda:-1"},
        {"dtype": "fp32"},
        {"seed": True},
        {"unknown": 1},
        {"model": {"variant": "not-a-release", "snapshot": "/staged/snapshot"}},
        {"model": {"variant": "siglip2-base-patch16-224", "snapshot": ""}},
        {"text": {"max_length": 0, "canonicalize": True}},
        {"text": {"max_length": True, "canonicalize": True}},
        {"text": {"max_length": 64, "canonicalize": "false"}},
        {"text": {"max_length": 64}},
    ],
)
def test_schema_rejects_invalid_model_text_and_runtime_values(manifest, change):
    """Only declared fields and supported scalar values pass catalog validation."""
    config = {**deepcopy(manifest["defaults"]), **change}
    with pytest.raises(ValidationError):
        Draft202012Validator(manifest["config_schema"]).validate(config)


@pytest.mark.parametrize(
    "lora",
    [
        {},
        {"unknown": {}},
        {"vision": None},
        {"vision": None, "text": None},
        {"text": []},
        {"vision": {"rank": 0, "alpha": 8}},
        {"vision": {"rank": True, "alpha": 8}},
        {"vision": {"rank": 2, "alpha": True}},
        {"vision": {"rank": 2}},
        {"vision": {"rank": 2, "alpha": 8, "extra": 1}},
    ],
)
def test_schema_requires_explicit_lora_rank_and_scale(manifest, lora):
    """An adapter configuration must specify at least one valid tower."""
    config = deepcopy(manifest["defaults"])
    config["model"]["lora"] = lora
    with pytest.raises(ValidationError):
        Draft202012Validator(manifest["config_schema"]).validate(config)


@pytest.mark.parametrize(
    "mode", ["none", "attribute_match_ignore", "attribute_plus_accessory_match_positive"]
)
def test_schema_allows_loss_choices_and_optional_inference_fields(manifest, mode):
    """Nullable paths and explicitly described checkpoint adapters remain supported."""
    config = deepcopy(manifest["defaults"])
    config["device"] = "cuda:1"
    config["train"].update({"siglip_loss_mask_mode": mode, "grad_clip_norm": None})
    config["model"]["lora"] = {"vision": {"rank": 64, "alpha": 128}, "text": None}
    config["inference"]["checkpoint"] = None
    Draft202012Validator(manifest["config_schema"]).validate(config)


def test_variants_match_the_catalog(catalog_models):
    """Released variants constrain model.variant and record each release's native resolution."""
    assert catalog_models["siglip2"]["variants"] == [variant.id for variant in SIGLIP2_VARIANTS]
    for model_id in ("siglip2", "siglip2-pas"):
        assert load_model(model_id)["model"]["variant"] in {variant.id for variant in SIGLIP2_VARIANTS}
    config = load_model(
        "siglip2",
        {"model": {"variant": "siglip2-so400m-patch16-256", "image_size": 224}},
    )
    assert config["model"]["image_size"] == 224
    config = load_model(
        "siglip2",
        {"model": {"variant": "siglip2-so400m-patch16-naflex", "image_size": 300}},
    )
    assert config["model"]["image_size"] == 300
    assert SIGLIP2_VARIANTS["siglip2-so400m-patch16-naflex"].is_dynamic
    assert not SIGLIP2_VARIANTS["siglip2-base-patch16-224"].is_dynamic


def test_configuration_imports_without_model_frameworks():
    """Config/workflow imports read no package data and need no model frameworks."""
    script = """
import importlib.abc
import importlib.util
import sys
from pathlib import Path
from unittest.mock import patch
PKG_ROOT = Path(importlib.util.find_spec("khai_pytorch").origin).parent
CORE_ROOT = Path(importlib.util.find_spec("khai.core").origin).parent
NON_PACKAGE = {".venv", ".venv-ops", "tests", "docs", "docker", "skills", ".agents", ".claude",
               "build", "dist", "__pycache__", ".pytest_cache", ".import_linter_cache"}
read_text = Path.read_text
def checked_read(path, *args, **kwargs):
    if Path(path).suffix not in {'.yaml', '.json'}:
        return read_text(path, *args, **kwargs)
    resolved = Path(path).resolve()
    for root in (PKG_ROOT, CORE_ROOT):
        if resolved.is_relative_to(root):
            rel = resolved.relative_to(root)
            if root == PKG_ROOT and rel.parts[0] in NON_PACKAGE:
                continue
            raise AssertionError(f'Import read package data: {path}')
    return read_text(path, *args, **kwargs)
class RejectWorkerImports(importlib.abc.MetaPathFinder):
    def find_spec(self, fullname, path=None, target=None):
        if fullname.startswith('khai.core.cv.catalog'):
            raise AssertionError(fullname)
        forbidden = {'torch', 'torchvision', 'transformers', 'PIL'}
        dotted = {'khai.op'}
        if fullname.split('.')[0] in forbidden or any(
                fullname == name or fullname.startswith(name + '.') for name in dotted):
            raise AssertionError(fullname)
sys.meta_path.insert(0, RejectWorkerImports())
with patch.object(Path, 'read_text', checked_read):
    from khai.core.cv.config import load_model
    from khai.core.cv.workflows.definitions import predefined_workflows
assert load_model('siglip2-pas')['model']['text_max_length'] == 64
assert predefined_workflows()
"""
    subprocess.run([sys.executable, "-c", script], check=True)


def test_recipe_augmentation_and_lr_pulse_options():
    """The crop switch, horizontal flip and learning-rate pulse default to the previous behaviour and are validated."""
    defaults = ExperimentConfig().model_dump(mode="json")
    assert defaults["dataset"]["augmentation"]["crop"] is True
    assert defaults["dataset"]["augmentation"]["horizontal_flip"] == 0.0
    assert defaults["train"]["optim"]["lr_pulse"] is None
    recipe = ExperimentConfig.model_validate({
        "dataset": {"augmentation": {"crop": False, "horizontal_flip": 0.5, "grayscale": 0.1}},
        "train": {"optim": {"lr_pulse": {"start_step": 1464, "steps": 244, "factor": 20.0}}},
    }).model_dump(mode="json")
    assert recipe["dataset"]["augmentation"]["crop"] is False
    assert recipe["dataset"]["augmentation"]["horizontal_flip"] == 0.5
    assert recipe["train"]["optim"]["lr_pulse"] == {"start_step": 1464, "steps": 244, "factor": 20.0}
    for bad in ({"dataset": {"augmentation": {"horizontal_flip": 1.5}}},
                {"train": {"optim": {"lr_pulse": {"start_step": 1, "steps": 0, "factor": 2.0}}}},
                {"train": {"optim": {"lr_pulse": {"start_step": 1, "steps": 5, "factor": 0.0}}}}):
        with pytest.raises(ValueError):
            ExperimentConfig.model_validate(bad)
