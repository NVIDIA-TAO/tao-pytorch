# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""SigLIP2/PAS recipes and constraints come from the model configuration package."""

import subprocess
import sys
from copy import deepcopy

import pytest
from jsonschema import Draft202012Validator, ValidationError
from khai.core.cv.config import load_model, loader, model_schema
from khai_pytorch.config.models.siglip2.dataset import (
    SigLIP2AugmentationConfig,
    SigLIP2DatasetConfig,
)
from khai_pytorch.config.models.siglip2.default_config import ExperimentConfig
from khai_pytorch.config.models.siglip2.model import SIGLIP2_VARIANTS
from khai_pytorch.config.models.siglip2.train import SigLIP2TrainConfig
from khai_pytorch.config.models.siglip2_pas.dataset import SigLIP2PasDatasetConfig
from khai_pytorch.config.models.siglip2_pas.default_config import (
    ExperimentConfig as PasExperimentConfig,
)
from khai_pytorch.config.models.siglip2_pas.train import SigLIP2PasTrainConfig


def test_siglip2_pas_specializes_this_repositorys_siglip2():
    """PAS's configuration specializes this repository's SigLIP2 one: its experiment config and
    the sections it redefines subclass the SigLIP2 classes, and the sections it does not
    (model, deploy, scoring) stay SigLIP2's own."""
    assert issubclass(PasExperimentConfig, ExperimentConfig)
    assert issubclass(SigLIP2PasTrainConfig, SigLIP2TrainConfig)
    assert issubclass(SigLIP2PasDatasetConfig, SigLIP2DatasetConfig)
    redefined = {"model_name", "model", "task_options", "train", "dataset"}
    for section in set(ExperimentConfig.model_fields) - redefined:
        assert PasExperimentConfig.model_fields[section].annotation is (
            ExperimentConfig.model_fields[section].annotation
        ), section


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
    assert set(manifest["operations"]) == {"predict", "evaluate", "train", "embed", "score", "infer", "export"}
    for value in (image, manifest):
        Draft202012Validator.check_schema(value["config_schema"])
        Draft202012Validator(value["config_schema"]).validate(value["defaults"])
    assert manifest["defaults"]["model"]["text_max_length"] == 64
    assert manifest["defaults"]["model"]["lora"] == {  # the catalog checkpoint's (TAO PAS v2.0) adapters
        "vision": {"rank": 64, "alpha": 128.0},
        "text": {"rank": 64, "alpha": 128.0},
    }
    assert image["defaults"]["model"]["lora"] is None  # plain SigLIP2 reads no adapters
    assert "presets" not in image  # plain SigLIP2 has no presets
    presets = manifest["presets"]
    assert {name: bool(preset.get("default")) for name, preset in presets.items()} == {
        "full_finetune": False,
        "lora": True,
    }
    lora = manifest["defaults"]  # khai's default siglip2-pas preset: AS's TAO PAS LoRA recipe
    assert lora == load_model("siglip2-pas", presets["lora"]["config"])
    assert loader._settings(presets["full_finetune"]["config"]) == loader._settings(
        presets["lora"]["config"]
    )  # every preset sets the same settings
    assert lora["peft"]["enabled"] is True
    for tower in ("vision", "text"):
        assert {key: lora["peft"][tower][key] for key in ("mode", "num_last_blocks", "rank", "alpha")} == {
            "mode": "lora",
            "num_last_blocks": 24,
            "rank": 64,
            "alpha": 128,
        }
    assert lora["train"]["optim"]["vision_lr"] == pytest.approx(9.13971426614473e-06)
    assert lora["train"]["optim"]["text_lr"] == pytest.approx(2.9080338560326244e-05)
    assert lora["train"]["precision"] == "fp16"
    assert lora["train"]["siglip_loss_mask_mode"] == "attribute_plus_accessory_match_positive"
    assert lora["dataset"]["train"]["batch_size"] * lora["train"]["accumulation_steps"] == 512
    assert lora["train"]["num_epochs"] == 5
    assert lora["dataset"]["augmentation"]["enabled"] is False

    full = load_model("siglip2-pas", presets["full_finetune"]["config"])

    assert full["peft"]["enabled"] is False
    assert full["train"]["optim"]["vision_lr"] == pytest.approx(1e-6)
    assert full["train"]["siglip_loss_mask_mode"] == "attribute_plus_accessory_match_ignore"
    assert (full["dataset"]["train"]["batch_size"], full["train"]["accumulation_steps"]) == (16, 1)
    assert full["dataset"]["augmentation"]["enabled"] is True
    assert ExperimentConfig().model_dump(mode="json")["train"]["siglip_loss_mask_mode"] == "none"
    assert (
        image["config_schema"]["$defs"]["SigLIP2ModelConfig"]
        == manifest["config_schema"]["$defs"]["SigLIP2ModelConfig"]
    )


def test_siglip2_augmentation_is_on_unless_switched_off():
    """``dataset.augmentation.enabled`` is a compatible addition: a SigLIP2 configuration that omits it augments."""
    assert SigLIP2AugmentationConfig().enabled is True
    assert SigLIP2AugmentationConfig(enabled=False).enabled is False


def test_the_pas_export_defaults_to_the_models_image_size(manifest):
    """The composed PAS recipe exports at its model's resolution (256 px), not the base recipe's
    224: an export Job needs no ``config.export`` override to get the right input dims."""
    config = load_model("siglip2-pas")
    assert config["model"]["image_size"] == 256
    assert config["export"]["input_height"] == config["export"]["input_width"] == 256
    assert manifest["defaults"]["export"]["input_height"] == 256


@pytest.mark.parametrize("model_id", ["siglip2", "siglip2-pas"])
def test_public_schema_preserves_inherited_automl_metadata(model_id):
    """Both model schemas describe tuning candidates without exposing checkpoint placeholders."""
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
    for name in ("pa_loss_weight", "pa_margin", "pa_inverse_temperature", "pa_top_ratio"):
        assert name not in training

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
NON_PACKAGE = {".venv", ".venv-ops", "tests", "docs", "docker", ".agents", ".claude",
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
    from khai.core.cv.config import installed, load_model
    from khai.core.cv.workflows.definitions import predefined_workflows
    from khai_pytorch.config import CONFIG
import yaml
import importlib.metadata
from khai.core.cv.workflows.declarations import install, load_components
# the predefined workflows are the installed declarations' joined gear documents — every installed
# stack's ``gear/`` folder, the way the host's ``Offers`` joins the describe documents (the workflows
# name steps across gears; the read_text guard covers import-time reads only, this is fixture setup)
gears = {}
for entry_point in importlib.metadata.entry_points(group="khai.stacks"):
    top = entry_point.value.split(":", 1)[0].split(".")[0]
    spec = importlib.util.find_spec(top)
    if spec is None or spec.origin is None:
        continue
    gear_dir = Path(spec.origin).parent / "gear"
    if not gear_dir.is_dir():
        continue
    gear_doc = (yaml.safe_load((gear_dir / "gear.yaml").read_text())
                if (gear_dir / "gear.yaml").is_file() else None)
    workflows = ({p.stem: yaml.safe_load(p.read_text())
                  for p in sorted((gear_dir / "workflows").glob("*.yaml"))}
                 if (gear_dir / "workflows").is_dir() else {})
    components = (load_components(gear_dir)
                  if (gear_dir / "components.yaml").is_file() else {})
    steps_doc = yaml.safe_load((gear_dir / "steps.yaml").read_text())
    slots = steps_doc.pop("slots", {})  # the describe join lifts ``slots:`` out of the steps
    gears[(gear_doc or {}).get("name") or entry_point.name] = {
        "gear": gear_doc, "steps": steps_doc, "slots": slots,
        "workflows": workflows, "components": components}
install({"gears": gears})
with installed(CONFIG):
    assert load_model('siglip2-pas')['model']['text_max_length'] == 64
assert "train" in predefined_workflows()
"""
    subprocess.run([sys.executable, "-c", script], check=True)
