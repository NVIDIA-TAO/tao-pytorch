# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""The model configurations keep common values reusable and recipes independently loadable."""

import importlib
import inspect
import subprocess
import sys
from pathlib import Path

import pytest
from khai.core.cv.config import load_model
from khai.core.cv.config.models import loader
from khai_pytorch.config.common import common_config

INFERENCE_ONLY = {"foundation-stereo", "fast-foundation-stereo"}


@pytest.mark.parametrize(
    "model_id,seed",
    [
        ("dinov3", 0),
        ("foundationpose", 0),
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


def test_model_package_classes_carry_the_model_prefix():
    """Every class defined in a model package (except ExperimentConfig) starts with the model prefix."""
    prefixes = {
        "dinov3": "DINOv3",
        "fast_foundation_stereo": "FastFoundationStereo",
        "foundation_stereo": "FoundationStereo",
        "foundationpose": "FoundationPose",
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
        required = expected | ({"mining.py"} if model_id == "siglip2" else set())
        if model_id in INFERENCE_ONLY:  # no dataset/train recipes until training is built
            required -= {"dataset.py", "train.py"}
        if model_id == "fast-foundation-stereo":  # reuses foundation-stereo's export config
            required -= {"deploy.py"}
        assert files == required, f"{model_id}: {sorted(files ^ required)}"


def test_discovered_models_cover_the_catalog(catalog_models):
    """Model ids come from package folder names; every catalog entry resolves to one."""
    assert sorted(loader._configurations()) == sorted(metadata["id"] for metadata in catalog_models.values())
    assert set(loader._configurations()) == {
        "dinov3",
        "fast-foundation-stereo",
        "foundation-stereo",
        "foundationpose",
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
        "khai.core.cv.config.models.loader",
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
class RejectOptionalImports(importlib.abc.MetaPathFinder):
    def find_spec(self, fullname, path=None, target=None):
        if fullname.startswith(('khai.core.cv.catalog', 'khai.core.cv.workflows')):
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
assert load_model('siglip2-pas')['device'] == 'cuda'  # khai's built-in model
with installed(CONFIG):  # this repository's models are declared only where its suites need them
    assert load_model('siglip2')['device'] == 'cuda'
assert load()['planner']['selection']['k'] == 3
"""
    subprocess.run([sys.executable, "-c", script, module], check=True)
