# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Shared configuration controls the SigLIP2 setup CLI and source provenance."""

import json
from pathlib import Path

import pytest
from khai.core.cv.config import load_model
from khai.core.cv.config import common as built_in_common
from khai.core.cv.config import models as built_in_models

from khai.op.loader import model_manifests, pack_config, shared_sources
from khai_pytorch.config import common as common_config
from khai_pytorch.config import models as model_configs
from khai_pytorch.ops.models.siglip2.scripts import setup

MODELS_DIR = Path(model_configs.__file__).resolve().parent
COMMON_DIR = Path(common_config.__file__).resolve().parent
BUILT_IN_MODELS_DIR = Path(built_in_models.__file__).resolve().parent  # khai's: siglip2_pas
BUILT_IN_COMMON_DIR = Path(built_in_common.__file__).resolve().parent


def test_dataset_entries_inherit_schema_defaults_without_mutating_overrides():
    """A list override still inherits each dataset entry's nullable paths and caption suffix."""
    manifest = model_manifests()["siglip2"]
    overrides = {"dataset": {"train": {"datasets": [{"image_dir": "/staged/images"}]}}}
    configured = pack_config(manifest, overrides)
    source = configured["dataset"]["train"]["datasets"][0]
    assert source["image_dir"] == "/staged/images"
    assert source["image_list_file"] is None
    assert source["caption_dir"] is None
    assert source["caption_file_suffix"] == ".txt"
    assert overrides["dataset"]["train"]["datasets"] == [{"image_dir": "/staged/images"}]


def test_setup_default_tracks_the_core_recipe(tmp_path, monkeypatch, capsys):
    """Setup prints current model overrides that the worker accepts without additional translation."""
    configuration = load_model("siglip2", {"model": {"variant": "siglip2-g-384"}})
    monkeypatch.setattr(setup, "load_model", lambda model_id: configuration)
    requests = []

    def download(repo, *, local_dir):
        """Stage metadata without network access and retain the selected repository name."""
        requests.append(repo)
        (local_dir / "model.safetensors").touch()
        (local_dir / "config.json").write_text(json.dumps({"vision_config": {"image_size": 384}}))
        return str(local_dir)

    monkeypatch.setattr(setup, "snapshot_download", download)
    setup.main(["--output", str(tmp_path)])
    result = json.loads(capsys.readouterr().out)
    assert requests == ["google/siglip2-giant-opt-patch16-384"]
    assert result["config"]["model"]["variant"] == "siglip2-g-384"
    assert "type" not in result["config"]["model"]
    assert result["config"]["model"]["image_size"] == 384
    assert result["checkpoint"] == str(tmp_path / "model.safetensors")
    configured = pack_config(model_manifests()["siglip2"], result["config"])
    assert configured["model"]["variant"] == "siglip2-g-384"


@pytest.mark.parametrize("source", [BUILT_IN_MODELS_DIR / "siglip2_pas/catalog.yaml",
                                    BUILT_IN_COMMON_DIR / "siglip2/default_config.py",
                                    BUILT_IN_MODELS_DIR / "siglip2_pas/experiment.yaml",
                                    BUILT_IN_COMMON_DIR / "common_config.py",
                                    MODELS_DIR / "siglip2/default_config.py", COMMON_DIR / "common_config.py"])
def test_metadata_and_configuration_are_in_the_binding_source_scope(source):
    """Bindings include shared defaults and recipes in their source identity."""
    assert any(source == path.resolve() or source.is_relative_to(path.resolve()) for path in shared_sources())


@pytest.mark.parametrize("value", [float("nan"), float("inf"), float("-inf")])
def test_loader_rejects_nonfinite_configuration_before_model_loading(value):
    """Nonfinite numbers fail at the configuration boundary before executing a model."""
    manifest = model_manifests()["siglip2_pas"]
    with pytest.raises(ValueError, match="expected finite JSON values"):
        pack_config(manifest, {"train": {"optim": {"vision_lr": value}}})
