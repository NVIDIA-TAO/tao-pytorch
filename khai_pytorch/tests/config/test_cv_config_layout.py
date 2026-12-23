# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""The model configurations keep common values reusable and recipes independently loadable."""

import importlib
import inspect
import subprocess
import sys
from pathlib import Path

import pytest
from khai.core.cv.config import load_model, loader
from khai.core.errors import ValidationError
from khai_pytorch.config.common import common_config


@pytest.mark.parametrize(
    "model_id,seed",
    [
        ("dinov3", 0),
        ("siglip2", 1234),
        ("siglip2-pas", 1234),
        ("segformer", 1234),
        ("oneformer", 123),
        ("mask-grounding-dino", 123),
    ],
)
def test_common_runtime_defaults_preserve_each_model_recipe(model_id, seed):
    """Sharing device/seed defaults preserves the seeds selected by individual models."""
    assert load_model(model_id)["device"] == "cuda"
    config = load_model(model_id)
    if model_id in {"siglip2", "siglip2-pas"}:
        assert config["train"]["seed"] == seed
        assert load_model(model_id, {"train": {"seed": 7}})["train"]["seed"] == 7
    else:
        assert config["seed"] == seed
        assert load_model(model_id, {"device": "cpu", "seed": 7})["seed"] == 7


def test_shared_config_sections_return_independent_values():
    """Editing a shared section cannot change subsequent model configuration."""
    defaults = common_config.RuntimeConfig().model_dump(mode="json")
    defaults["device"] = "cpu"
    defaults["task_options"]["ignored"] = True
    schema = common_config.RuntimeConfig.model_json_schema()
    schema["$defs"]["Device"]["enum"].clear()
    assert common_config.RuntimeConfig().device == "cuda"
    assert common_config.RuntimeConfig().task_options == {}
    fresh = common_config.RuntimeConfig.model_json_schema()
    assert fresh["$defs"]["Device"]["enum"] == ["cpu", "cuda"]


def test_model_specific_constraints_are_preserved():
    """PAS keeps explicit CUDA-device support and rejects unknown LoRA fields."""
    assert load_model("siglip2-pas", {"device": "cuda:1", "train": {"seed": 7}})["train"]["seed"] == 7
    with pytest.raises(ValueError):
        load_model("siglip2", {"device": "mps"})
    with pytest.raises(ValueError):
        load_model("siglip2-pas", {"model": {"lora": {"vision": {"rank": 2, "alpha": 8, "device": "cuda"}}}})


DATA_METHOD_FIELD_PREFIXES = ("gap_", "mining_")
DATA_METHOD_FIELD_NAMES = {"gap_options", "vocab_dir"}


def _property_names(node):
    """Every field name of every object nested in a JSON schema (``properties`` anywhere)."""
    for key, value in node.items():
        if key == "properties" and isinstance(value, dict):
            yield from value
        if isinstance(value, dict):
            yield from _property_names(value)
        elif isinstance(value, list):
            for item in value:
                if isinstance(item, dict):
                    yield from _property_names(item)


@pytest.mark.parametrize(
    "model_id",
    ["dinov3", "mask-grounding-dino", "oneformer", "segformer", "siglip2", "siglip2-pas"],
)
def test_no_model_config_field_names_a_data_method_setting(model_id):
    """Analysis/mining settings are the data gear's: no model config field is ``gap_options``,
    ``vocab_dir`` or starts ``gap_`` / ``mining_``."""
    schema = loader._configuration(model_id).ExperimentConfig.model_json_schema()
    offenders = {name for name in _property_names(schema)
                 if name in DATA_METHOD_FIELD_NAMES
                 or name.startswith(DATA_METHOD_FIELD_PREFIXES)}
    assert offenders == set(), f"{model_id}: {sorted(offenders)}"


def test_a_legacy_gap_options_key_still_loads():
    """A stored config written while ``gap_options`` was a field still loads through the gates:
    the published ``legacy`` declares the drop, ``load_model`` applies it before the schema."""
    recipe = loader.model_recipe("siglip2-pas")
    assert recipe["legacy"] == [
        {"drop": "gap_options", "reason": "data-method settings moved to the methods' params"},
        {"rename": "mining", "to": "scoring",
         "reason": "the scoring configuration section was renamed from mining"},
        {"drop": "train.pa_loss_weight", "reason": "PA-loss placeholder; never read"},
        {"drop": "train.pa_margin", "reason": "PA-loss placeholder; never read"},
        {"drop": "train.pa_inverse_temperature", "reason": "PA-loss placeholder; never read"},
        {"drop": "train.pa_top_ratio", "reason": "PA-loss placeholder; never read"},
    ]
    config = load_model("siglip2-pas", {"gap_options": {"vocab_dir": "/data/vocab"}})
    assert "gap_options" not in config


def test_a_legacy_pa_loss_key_still_loads():
    """A stored config written while the never-read PA-loss placeholders were fields still loads:
    the published ``legacy`` declares each drop."""
    config = load_model(
        "siglip2-pas",
        {"train": {"pa_loss_weight": None, "pa_margin": None,
                   "pa_inverse_temperature": None, "pa_top_ratio": None}})
    assert "pa_loss_weight" not in config["train"]


def test_a_legacy_khai_deft_key_still_loads():
    """A stored config written while the never-read ``KHAI_DEFT_*`` controls were fields still
    loads: the published ``legacy`` declares each drop."""
    recipe = loader.model_recipe("mask-grounding-dino")
    assert {entry["drop"] for entry in recipe["legacy"]} >= {
        "train_env.KHAI_DEFT_MINING_THRESHOLD", "train_env.KHAI_DEFT_HARD_THRESHOLD",
        "train_env.KHAI_DEFT_ITERATION", "train_env.KHAI_DEFT_ITERATIONS_TOTAL"}
    config = load_model(
        "mask-grounding-dino",
        {"train_env": {"KHAI_DEFT_MINING_THRESHOLD": "0.7", "KHAI_DEFT_HARD_THRESHOLD": "0.3",
                       "KHAI_DEFT_ITERATION": "1", "KHAI_DEFT_ITERATIONS_TOTAL": "1"}})
    assert "KHAI_DEFT_MINING_THRESHOLD" not in config["train_env"]


def test_an_undeclared_unknown_config_key_is_still_refused():
    """Only declared legacy keys drop: an unknown field is still a schema violation."""
    with pytest.raises(ValidationError):
        load_model("siglip2-pas", {"vocab_dir": "/data/vocab"})


def test_model_package_classes_carry_the_model_prefix():
    """Every class defined in a model package (except ExperimentConfig) starts with the model prefix."""
    prefixes = {
        "dinov3": "DINOv3",
        "mask_grounding_dino": "MaskGroundingDino",
        "oneformer": "OneFormer",
        "segformer": "SegFormer",
        "siglip2": "SigLIP2",
        "siglip2_pas": "SigLIP2Pas",
    }
    for model_id, module in loader._configurations().items():
        package = module.__package__
        for py in Path(module.__file__).parent.glob("*.py"):
            source = importlib.import_module(f"{package}.{py.stem}")
            for name, cls in vars(source).items():
                if inspect.isclass(cls) and cls.__module__ == source.__name__ and name != "ExperimentConfig":
                    assert name.startswith(prefixes[model_id.replace("-", "_")]), f"{model_id}: {name}"


def test_model_packages_follow_the_role_layout():
    """Every model package holds exactly the TAO-style role files."""
    expected = {
        "__init__.py",
        "catalog.yaml",
        "default_config.py",
        "experiment.yaml",
        "model.py",
        "dataset.py",
        "train.py",
        "deploy.py",
    }
    for model_id, module in loader._configurations().items():
        package = Path(module.__file__).parent
        files = {entry.name for entry in package.iterdir() if entry.is_file()}
        required = expected | ({"scoring.py"} if model_id == "siglip2" else set())
        assert files == required, f"{model_id}: {sorted(files ^ required)}"


def test_discovered_models_cover_the_catalog(catalog_models):
    """Model ids come from package folder names; every catalog entry resolves to one."""
    assert sorted(loader._configurations()) == sorted(metadata["id"] for metadata in catalog_models.values())
    assert set(loader._configurations()) == {
        "dinov3",
        "mask-grounding-dino",
        "oneformer",
        "segformer",
        "siglip2",
        "siglip2-pas",
    }


@pytest.mark.parametrize(
    "module",
    [
        "khai_pytorch.config.common.common_config",
        "khai_pytorch.config.models.siglip2.default_config",
        "khai_pytorch.config.models.dinov3.default_config",
        "khai_pytorch.config.models.segformer.default_config",
        "khai_pytorch.config.models.oneformer.default_config",
        "khai_pytorch.config.models.mask_grounding_dino.default_config",
        "khai.core.cv.config.loader",
    ],
)
def test_configuration_import_order_needs_no_file_reads_or_model_frameworks(module):
    """Common-first and model-first imports stay independent of registry and GPU initialization."""
    script = """
import importlib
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
# ``defaults.load()`` checks the request's gear workflows against the installed declarations, so the
# declaration registry's leaf modules are allowed; the workflow engine (``definitions``, ``validate``,
# ``build``, ...) and the catalog reader stay out of a configuration import.
DECLARATION_LEAVES = {'khai.core.cv.workflows', 'khai.core.cv.workflows.declarations',
                      'khai.core.cv.workflows.steps'}
class RejectOptionalImports(importlib.abc.MetaPathFinder):
    def find_spec(self, fullname, path=None, target=None):
        if fullname.startswith('khai.core.cv.catalog') or (
                fullname.startswith('khai.core.cv.workflows')
                and fullname not in DECLARATION_LEAVES):
            raise AssertionError(fullname)
        forbidden = {'torch', 'transformers', 'omegaconf', 'hydra'}
        dotted = {'khai.op', 'khai.harness'}
        if fullname.split('.')[0] in forbidden or any(
                fullname == name or fullname.startswith(name + '.') for name in dotted):
            raise AssertionError(fullname)
sys.meta_path.insert(0, RejectOptionalImports())
with patch.object(Path, 'read_text', checked_read):
    importlib.import_module(sys.argv[1])
from khai.core.cv.config import installed, load_model
from khai.core.cv.defaults import load
from khai_pytorch.config import CONFIG
with installed(CONFIG):  # this repository's models are declared only where its suites need them
    assert load_model('siglip2-pas')['device'] == 'cuda'
    assert load_model('siglip2')['device'] == 'cuda'
assert load()['planner']['selection']['k'] == 3
"""
    subprocess.run([sys.executable, "-c", script, module], check=True)
