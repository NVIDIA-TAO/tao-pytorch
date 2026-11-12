# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Shared experiment defaults support typed inheritance without a training runtime."""

import importlib
import pkgutil
import subprocess
import sys
from typing import Annotated

import pytest
from pydantic import BaseModel, Field

import khai_pytorch.config.common as common
from khai_pytorch.config.common.common_config import (
    CalibrationConfig,
    CheckpointerConfig,
    CommonExperimentConfig,
    CuDNNConfig,
    EvaluateConfig,
    ExportConfig,
    FineTuneConfig,
    GenTrtEngineConfig,
    InferenceConfig,
    TrainConfig,
    TrtConfig,
    WandBConfig,
)
from khai_pytorch.config.common.fields import LearningRate, Tunable
from khai_pytorch.config.common.variants import ModelVariant, VariantRegistry
from khai.core.cv.schema.common import Document, Positive, PositiveFloat
from khai.core.validation import validate_json


class ModelTrainConfig(TrainConfig):
    """A model can specialize defaults and add fields without repeating shared settings."""

    num_epochs: Positive = 20
    learning_rate: PositiveFloat = 0.0001


class ModelExperimentConfig(CommonExperimentConfig):
    """A model chooses the operation sections it supports."""

    model_name: str = "example"
    train: ModelTrainConfig = Field(default_factory=ModelTrainConfig)
    evaluate: EvaluateConfig = Field(default_factory=EvaluateConfig)


def test_model_inherits_defaults_and_validates_nested_overrides():
    """Partial model overrides preserve inherited values and nested constraints."""
    experiment = ModelExperimentConfig.parse(
        {"results_dir": None, "train": {"num_epochs": 5, "cudnn": {"benchmark": True}}}
    )
    assert experiment.model_name == "example"
    assert experiment.train.num_epochs == 5
    assert experiment.train.learning_rate == 0.0001
    assert experiment.train.cudnn.deterministic is True
    assert experiment.train.cudnn.benchmark is True
    assert experiment.evaluate.checkpoint is None
    assert ModelExperimentConfig().train.num_epochs == 20
    assert TrainConfig().num_epochs == 10
    with pytest.raises(ValueError, match="learning_rate"):
        ModelExperimentConfig.parse({"train": {"learning_rate": -1}})
    with pytest.raises(ValueError, match="num_epochs"):
        ModelExperimentConfig.parse({"train": {"num_epochs": 0}})


def test_mutable_defaults_are_not_shared_between_experiments():
    """Editing one model's GPU IDs and tracking tags does not change another's defaults."""
    first = ModelExperimentConfig()
    first.train.gpu_ids.append(1)
    first.wandb.tags.append("test")
    second = ModelExperimentConfig()
    assert second.train.gpu_ids == [0]
    assert second.wandb.tags == ["training", "khai"]
    first_trt = TrtConfig()
    first_trt.layers_precision.append("layer:fp32")
    assert TrtConfig().layers_precision == []


def test_field_metadata_is_exposed_in_schema_without_becoming_config():
    """Consumers discover descriptions and tuning eligibility through JSON Schema only."""
    training = TrainConfig.model_json_schema()["properties"]
    assert training["num_gpus"]["description"] == "Number of GPUs per node for training."
    assert "automl" not in training["num_epochs"]
    assert training["num_epochs"]["minimum"] == 1
    assert "automl" not in training["num_gpus"]
    assert "automl" not in training["resume_training_checkpoint_path"]

    export_schema = ExportConfig.model_json_schema()
    channels = export_schema["properties"]["input_channel"]
    assert channels["description"] == "Image input channels: 1 for grayscale or 3 for RGB."
    assert export_schema["$defs"][channels["$ref"].rsplit("/", 1)[-1]]["enum"] == [1, 3]
    assert "automl" not in channels
    assert (
        InferenceConfig.model_json_schema()["properties"] == EvaluateConfig.model_json_schema()["properties"]
    )

    values = TrainConfig.parse({"num_epochs": 5}).model_dump(mode="json")
    assert values["num_epochs"] == 5
    assert "automl" not in values
    with pytest.raises(ValueError, match="automl"):
        TrainConfig.parse({"automl": {}})


def test_shared_export_format_uses_a_descriptive_field_name():
    """Common export defaults and overrides serialize the same explicit format key."""
    assert ExportConfig().export_format == "onnx"
    config = ExportConfig.parse({"export_format": "xdl"})
    assert config.model_dump(mode="json")["export_format"] == "xdl"
    assert "format" not in ExportConfig.model_json_schema()["properties"]


@pytest.mark.parametrize(
    "config_class",
    [
        WandBConfig,
        CuDNNConfig,
        CheckpointerConfig,
        TrainConfig,
        EvaluateConfig,
        InferenceConfig,
        ExportConfig,
        CalibrationConfig,
        TrtConfig,
        GenTrtEngineConfig,
        CommonExperimentConfig,
        ModelExperimentConfig,
    ],
)
def test_defaults_are_valid_json_and_unknown_fields_are_rejected(config_class):
    """Defaults round-trip through typed and JSON Schema validation without accepting typos."""
    values = config_class().model_dump(mode="json")
    assert config_class.parse(values).model_dump(mode="json") == values
    validate_json(values, config_class.model_json_schema())
    with pytest.raises(ValueError, match="unrecognized"):
        config_class.parse({"unrecognized": 1})


@pytest.mark.parametrize(
    "config_class,overrides",
    [
        (TrainConfig, {"num_gpus": 0}),
        (TrainConfig, {"gpu_ids": [-1]}),
        (TrainConfig, {"gpu_ids": []}),
        (TrainConfig, {"num_epochs": "20"}),
        (TrainConfig, {"seed": -2}),
        (TrainConfig, {"cudnn": {"deterministic": "false"}}),
        (TrainConfig, {"checkpoint_interval_unit": "batch"}),
        (CheckpointerConfig, {"mode": "highest"}),
        (CheckpointerConfig, {"save_top_k": 0}),
        (EvaluateConfig, {"batch_size": 0}),
        (InferenceConfig, {"batch_size": -2}),
        (ExportConfig, {"input_height": 0}),
        (ExportConfig, {"batch_size": 0}),
        (ExportConfig, {"format": "onnx"}),
        (ExportConfig, {"export_format": "unknown"}),
        (CalibrationConfig, {"cal_batches": 0}),
        (TrtConfig, {"min_batch_size": 0}),
        (GenTrtEngineConfig, {"gpu_id": -1}),
    ],
)
def test_invalid_settings_fail_in_typed_and_json_validation(config_class, overrides):
    """Types, enums and numeric bounds agree at both public configuration boundaries."""
    with pytest.raises(ValueError):
        config_class.parse(overrides)
    with pytest.raises(ValueError):
        validate_json(overrides, config_class.model_json_schema())


@pytest.mark.parametrize(
    "config_class,paths",
    [
        (TrainConfig, ["resume_training_checkpoint_path", "results_dir"]),
        (CheckpointerConfig, ["dirpath"]),
        (EvaluateConfig, ["checkpoint", "trt_engine", "results_dir"]),
        (InferenceConfig, ["checkpoint", "trt_engine", "results_dir"]),
        (ExportConfig, ["checkpoint", "onnx_file", "results_dir"]),
        (CalibrationConfig, ["cal_image_dir", "cal_cache_file"]),
        (GenTrtEngineConfig, ["onnx_file", "trt_engine", "timing_cache", "results_dir"]),
        (CommonExperimentConfig, ["results_dir"]),
    ],
)
def test_templates_allow_unset_paths(config_class, paths):
    """Paths remain null until the caller supplies operation-specific assets."""
    overrides = dict.fromkeys(paths)
    parsed = config_class.parse(overrides).model_dump(mode="json")
    assert all(parsed[path] is None for path in paths)
    validate_json(overrides, config_class.model_json_schema())


def test_tunable_travels_with_the_annotation_and_keeps_constraints():
    """A redeclared tuning candidate keeps its marker, bound, description and rejection."""

    class TunedConfig(Document):
        """A section with one declared tuning candidate."""

        lr: Annotated[PositiveFloat, Tunable(1e-6, 1e-3, scale="log")] = Field(
            default=0.0001, description="Optimizer learning rate."
        )

    field = TunedConfig.model_json_schema()["properties"]["lr"]
    assert field["automl"] == {"low": 1e-6, "high": 1e-3, "scale": "log", "default_search": True}
    assert field["exclusiveMinimum"] == 0
    assert field["description"] == "Optimizer learning rate."
    assert any(isinstance(item, Tunable) for item in TunedConfig.model_fields["lr"].metadata)
    with pytest.raises(ValueError, match="lr"):
        TunedConfig.parse({"lr": 0})

    class RedeclaredConfig(TunedConfig):
        """A subclass redeclaring the candidate keeps the marker with its own default."""

        lr: Annotated[PositiveFloat, Tunable(1e-6, 1e-3, scale="log")] = Field(
            default=0.0002, description="Decoder learning rate."
        )

    redeclared = RedeclaredConfig.model_json_schema()["properties"]["lr"]
    assert redeclared["automl"]["low"] == 1e-6
    assert redeclared["default"] == 0.0002
    assert redeclared["description"] == "Decoder learning rate."


def test_variant_registry_is_a_field_constraint_and_lookup():
    """Registry ids form the field enum; unknown ids and duplicates are rejected."""
    variants = VariantRegistry(
        ModelVariant(id="small", image_size=224),
        ModelVariant(id="dynamic"),
    )
    assert [variant.id for variant in variants] == ["small", "dynamic"]
    assert variants["small"].image_size == 224
    assert variants["dynamic"].image_size is None
    with pytest.raises(ValueError, match="Duplicate model variant id"):
        VariantRegistry(ModelVariant(id="small"), ModelVariant(id="small"))

    class Section(Document):
        """A field constrained to the registered variant ids."""

        variant: Annotated[str, variants]

    assert Section.model_json_schema()["properties"]["variant"]["enum"] == ["small", "dynamic"]
    assert Section.parse({"variant": "dynamic"}).variant == "dynamic"
    with pytest.raises(ValueError, match="variant"):
        Section.parse({"variant": "unknown"})


def test_common_config_import_needs_no_runtime_or_yaml_reads():
    """Importing and instantiating defaults is safe on a host without model dependencies."""
    script = """
import importlib.abc
import importlib.util
import sys
from pathlib import Path
from unittest.mock import patch

# The guarded trees, resolved before the patch: the whole ``khai.core`` package (the old
# ``khai_core``) and the ``khai_pytorch`` package's code/data dirs — never its .venv, tests,
# docs, docker or skills folders, which are not part of the import package.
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
            raise AssertionError(f'Configuration read on import: {path}')
    return read_text(path, *args, **kwargs)

class RejectRuntimeImports(importlib.abc.MetaPathFinder):
    def find_spec(self, fullname, path=None, target=None):
        forbidden = {'torch', 'transformers', 'omegaconf', 'hydra', 'wandb'}
        dotted = {'khai.op', 'khai.harness'}
        if fullname.split('.')[0] in forbidden or any(
                fullname == name or fullname.startswith(name + '.') for name in dotted):
            raise AssertionError(fullname)

sys.meta_path.insert(0, RejectRuntimeImports())
with patch.object(Path, 'read_text', checked_read):
    from khai_pytorch.config.common.common_config import CommonExperimentConfig, TrainConfig
    assert CommonExperimentConfig().wandb.enable is False
    assert TrainConfig().num_epochs == 10
"""
    subprocess.run([sys.executable, "-c", script], check=True)


def test_common_config_never_marks_fields_as_tuning_candidates():
    """AutoML candidacy is a per-model decision; shared common stays neutral."""
    flagged = []
    for info in pkgutil.iter_modules(common.__path__):
        module = importlib.import_module(f"{common.__name__}.{info.name}")
        for cls in vars(module).values():
            if isinstance(cls, type) and issubclass(cls, BaseModel) and cls.__module__ == module.__name__:
                flagged += [
                    f"{module.__name__}.{cls.__name__}.{name}"
                    for name, field in cls.model_fields.items()
                    if any(isinstance(m, Tunable) for m in field.metadata)
                ]
    assert flagged == []


def test_models_opt_in_to_tuning_with_tunable_alias():
    """Shared aliases stay neutral; a model marks a field tunable with Tunable(...)."""

    class ModelTrain(FineTuneConfig):
        lr: Annotated[LearningRate, Tunable(1e-6, 1e-3, scale="log")] = 0.00006

    props = ModelTrain.model_json_schema()["properties"]
    assert props["lr"]["automl"]
    assert props["lr"]["description"] == "Optimizer learning rate."
    assert props["lr"]["exclusiveMinimum"] == 0
    with pytest.raises(ValueError):
        ModelTrain.parse({"lr": 0})

    base_props = FineTuneConfig.model_json_schema()["properties"]
    assert "automl" not in base_props["lr"]
    assert base_props["lr"]["description"] == "Optimizer learning rate."


def test_tracking_defaults_offline_and_rejects_unknown_modes():
    """W&B stays off until enabled, runs offline by default and names no credential field."""
    options = WandBConfig()
    assert (options.enable, options.mode) == (False, "offline")
    assert WandBConfig(mode="online").mode == "online"
    with pytest.raises(ValueError):
        WandBConfig(mode="disabled")
    assert not {name for name in WandBConfig.model_fields if "key" in name or "token" in name}
    assert TrainConfig().log_every_n_steps == 50
    with pytest.raises(ValueError):
        TrainConfig(log_every_n_steps=0)
