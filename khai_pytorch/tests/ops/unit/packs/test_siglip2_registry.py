# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Catalog-driven execution and independence of the image and PAS packs."""
import json
import subprocess
import sys

import numpy as np
from PIL import Image
import pytest
import torch

from khai.op.cli import main, selfcheck
from khai_pytorch.config.models.siglip2.default_config import ExperimentConfig
from khai.op.loader import discover, load_entry, load_manifest, pack_config
from siglip2_support import single_thread, staged_model  # noqa: F401
from support import job_values


def test_discovery_without_optional_model_frameworks():
    """Restored core imports and catalog listing work without GPU/model packages."""
    script = """
import importlib.abc
import sys
class RejectModelImports(importlib.abc.MetaPathFinder):
    def find_spec(self, fullname, path=None, target=None):
        if fullname.split('.')[0] in {'torch', 'torchvision', 'transformers', 'PIL', 'huggingface_hub'}:
            raise AssertionError(fullname)
sys.meta_path.insert(0, RejectModelImports())
from khai_pytorch.ops.pack import ModelPack
from khai.core.cv.config import installed
from khai.op.cli import main
from khai_pytorch.config import CONFIG
with installed(CONFIG):  # base siglip2 is not built into khai: this repository declares it
    raise SystemExit(main(['list']))
"""
    result = subprocess.run([sys.executable, "-c", script], capture_output=True, text=True, check=True)
    models = {item["id"] for item in json.loads(result.stdout)}
    assert {"siglip2", "siglip2-pas"} <= models


def test_catalog_recipes_keep_independent_validated_configs():
    """Both model configurations reject obsolete keys and preserve their own recipe defaults."""
    packs = discover()
    image = load_manifest(packs["siglip2"])
    pas = load_manifest(packs["siglip2-pas"])
    with pytest.raises(ValueError):
        pack_config(image, {"text": {"max_length": 64}})
    with pytest.raises(ValueError):
        pack_config(pas, {"train": {"temperature": 0.05}})
    assert ExperimentConfig().model_dump(mode="json")["train"]["siglip_loss_mask_mode"] == "none"
    assert pack_config(image, {}) == image["defaults"]
    assert pack_config(pas, {}) == pas["defaults"]


def test_pas_selfcheck_merges_catalog_defaults_and_requires_staging(staged_model):
    """A minimal override resolves from core; missing assets fail without model loading."""
    directory = discover()["siglip2-pas"]
    overrides = {"device": "cpu", "model": {"variant": staged_model.version, "snapshot": str(staged_model.root),
                                            "image_size": 8, "text_max_length": 8}}
    result = selfcheck(directory, overrides)
    assert result["ready"], result["blockers"]
    assert result["layout_issues"] == []
    missing = selfcheck(directory, {"device": "cpu"})
    assert not missing["ready"]
    assert any("staged" in reason for reason in missing["blockers"])


def test_pas_rejects_unavailable_cuda_before_loading(staged_model, monkeypatch):
    """CUDA indices must name available devices in both readiness and execution."""
    directory = discover()["siglip2-pas"]
    manifest = load_manifest(directory)
    config = pack_config(manifest, staged_model.configuration())
    pack = load_entry(directory, manifest)(manifest, directory, config)
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    for device in ("cuda", "cuda:1"):
        config["device"] = device
        assert "CUDA" in pack.selfcheck()["blockers"][0]
        with pytest.raises(RuntimeError, match="CUDA"):
            pack.load(staged_model.root / "missing-checkpoint")
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "device_count", lambda: 1)
    assert "unavailable" in pack.selfcheck()["blockers"][0]
    with pytest.raises(ValueError, match="unavailable"):
        pack.load(staged_model.root / "missing-checkpoint")
    assert pack.model is None


def test_registered_pas_cli_inference_embedding_training_and_evaluation(staged_model, tmp_path, capsys):
    """Run real tiny networks through CLI selection, defaults, artifacts and native reload."""
    rows = []
    for index, color in enumerate(("red", "blue", "red", "blue")):
        Image.new("RGB", (12, 8), color).save(tmp_path / f"{index}.png")
        rows.append({"sample_id": str(index), "file_name": f"{index}.png", "identity": color,
                     "caption": f"{color} shirt", "image_attr_values": [index % 2], "text_attr_values": [index % 2],
                     "image_accessory_ids": [index % 2 + 1], "text_accessory_ids": []})
    data, config, values = (tmp_path / name for name in ("rows.jsonl", "config.json", "values.json"))
    data.write_text("".join(json.dumps(row) + "\n" for row in rows))
    # Leave optimizer/loss/tower fields to the catalog, exercising the real default merge.
    configured = staged_model.configuration()
    configured["train"]["num_epochs"] = 1
    config.write_text(json.dumps(configured))
    values.write_text(json.dumps(job_values()))
    common = ["--model", "siglip2-pas", "--checkpoint", str(staged_model.checkpoint),
              "--data", str(data), "--images", str(tmp_path), "--config", str(config), "--values", str(values)]
    for operation in ("evaluate", "train", "analyze"):
        output = tmp_path / operation
        assert main([operation, *common, "--output", str(output)]) == 0
        result = json.loads((output / "result.json").read_text())
        assert result["model"] == "siglip2-pas" and result["status"] == "succeeded"
        if operation == "train":
            saved = torch.load(output / result["checkpoint"], weights_only=True)
            assert saved["config"]["train"]["siglip_loss_mask_mode"] == "attribute_plus_accessory_match_positive"
            assert saved["config"]["peft"]["enabled"] and saved["config"]["model"]["lora"] is None
            reference = staged_model.model.state_dict()
            assert saved["state_dict"].keys() == reference.keys()             # the LoRA adapters merged
            for tower in ("vision_model.", "text_model."):                     # the default adapts both towers
                assert any(not torch.equal(saved["state_dict"][key], before)
                           for key, before in reference.items() if key.startswith(tower))
        else:
            assert set(result["metrics"]) == {"retrieval_map", "recall_at_1", "recall_at_5"}
    data.write_text(json.dumps({"sample_id": "caption", "text": "red shirt"}) + "\n")
    for operation in ("inference", "embed"):
        assert main([operation, *common, "--output", str(tmp_path / operation)]) == 0
    vectors = np.load(tmp_path / "embed/embeddings.npy", allow_pickle=False)
    assert vectors.shape == (1, 8) and np.isfinite(vectors).all()
    np.testing.assert_allclose(np.linalg.norm(vectors, axis=1), 1, atol=1e-6)
    capsys.readouterr()


def test_paired_training_never_imports_pas(staged_model, tmp_path):
    """Ordinary paired training runs with every PAS worker import forbidden."""
    rows = []
    for index in range(4):
        Image.new("RGB", (12, 8), "red" if index < 2 else "blue").save(tmp_path / f"{index}.png")
        rows.append({"sample_id": str(index), "file_name": f"{index}.png", "identity": index // 2, "caption": "red shirt" if index < 2 else "blue shirt"})
    data, config = tmp_path / "images.jsonl", tmp_path / "image-config.json"
    data.write_text("".join(json.dumps(row) + "\n" for row in rows))
    configured = staged_model.configuration()
    configured["model_name"] = "siglip2"
    configured["train"].update(num_epochs=1, siglip_loss_mask_mode="none")
    configured["dataset"]["train"]["batch_size"] = 4
    configured["dataset"]["train"]["include_attribute_metadata"] = False
    configured["dataset"]["val"]["datasets"] = []
    configured["train"]["checkpointer"]["enable_topk"] = False
    configured["peft"]["enabled"] = False
    config.write_text(json.dumps(configured))
    script = """
import importlib.abc
import sys
class RejectPasImports(importlib.abc.MetaPathFinder):
    def find_spec(self, fullname, path=None, target=None):
        if fullname.startswith('khai_pytorch.ops.models.siglip2_pas'):
            raise AssertionError(fullname)
sys.meta_path.insert(0, RejectPasImports())
from khai.core.cv.config import installed
from khai.op.cli import main
from khai_pytorch.config import CONFIG
with installed(CONFIG):  # base siglip2 is not built into khai: this repository declares it
    raise SystemExit(main(sys.argv[1:]))
"""
    output = tmp_path / "image-training"
    subprocess.run([sys.executable, "-c", script, "train", "--model", "siglip2", "--checkpoint",
                    str(staged_model.checkpoint), "--data", str(data), "--images", str(tmp_path),
                    "--config", str(config), "--output", str(output)], check=True, capture_output=True, text=True)
    result = json.loads((output / "result.json").read_text())
    assert result["model"] == "siglip2" and (output / result["checkpoint"]).is_file()
