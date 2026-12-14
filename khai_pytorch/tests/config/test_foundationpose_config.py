# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""The explicit FoundationPose worker pack has the same contract as its typed catalog entry."""

import json
from pathlib import Path

import pytest
from khai.core.cv.catalog.reader import model_manifests
from khai.core.cv.config import load_model
from khai.core.cv.container import JobRequest
from khai.core.cv.payloads import OPERATION_TYPE
from khai.core.cv.schema import PackJob


def test_foundationpose_pack_manifest_matches_catalog():
    """Check that the pack and catalog publish the same operations, tasks and training defaults."""
    pack = Path(__file__).resolve().parents[2] / "ops" / "models" / "foundationpose"
    manifest = json.loads((pack / "manifest.json").read_text())
    assert manifest == model_manifests()["foundationpose"]
    assert manifest["operations"] == ["train", "infer"]
    assert manifest["tasks"] == ["pose.6d.v1"]
    assert manifest["requirements"]["device"] == "cpu"
    assert manifest["defaults"]["device"] == "cuda"
    assert manifest["defaults"]["train"] == {
        "stage": "joint",
        "epochs": 5,
        "batch_size": 1,
        "refiner_lr": 1e-6,
        "scorer_lr": 2e-6,
    }


def test_finetune_skill_job_uses_pack_defaults():
    """Keep the shipped example runnable under the worker contract and the pack's joint recipe."""
    skill = Path(__file__).resolve().parents[2] / "skills" / "khai-foundationpose-finetune"
    request = JobRequest.check(json.loads((skill / "assets" / "joint-job.json").read_text()), "skill job")
    job = PackJob.check(request["payload"], "skill payload")
    assert request["payload_type"] == OPERATION_TYPE
    assert request["operation"] == job["operation"] == "train"
    assert job["model"] == "foundationpose"
    defaults = load_model(job["model"])["train"]
    assert {**job["config"]["train"], "epochs": job["epochs"]} == defaults
    assert job["training"]["manifest"] != job["validation"]["manifest"]


def test_foundationpose_accepts_stage_and_bop_overrides():
    """Check training stages, BOP split overrides and rejection of invalid training settings."""
    for stage in ("refiner", "scorer", "joint"):
        cfg = load_model("foundationpose", {"device": "cpu", "train": {"stage": stage}, "dataset": {"split": "test"}})
        assert cfg["train"]["stage"] == stage
        assert cfg["dataset"] == {"split": "test", "validation_split": None, "models_dir": "models"}
    assert (
        load_model("foundationpose", {"dataset": {"validation_split": "val"}})["dataset"]["validation_split"] == "val"
    )
    for override in ({"stage": "other"}, {"batch_size": 0}, {"refiner_lr": -1}, {"epochs": 0}):
        with pytest.raises(ValueError):
            load_model("foundationpose", {"train": override})


def test_foundationpose_inference_settings():
    """Check inference defaults, tracking overrides and validation of modes and numeric bounds."""
    settings = load_model("foundationpose")["inference"]
    assert settings["mode"] == "register" and settings["policy"] == "fixed" and settings["symmetry"] == "bop"
    overrides = {"mode": "track", "fix_options": {"icp_priors": ["points"]}}
    assert load_model("foundationpose", {"inference": overrides})["inference"] == {**settings, **overrides}
    for bad in ({"symmetry": "unknown"}, {"mode": "stream"}, {"registration_iterations": 0}, {"chunk_size": 0}):
        with pytest.raises(ValueError):
            load_model("foundationpose", {"inference": bad})
