# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Shared CPU fixtures for the pack suites.

The fake Mask Grounding DINO pack keeps the real manifest, khai-op runner and referring task (data format,
scoring, gap analysis); only the network is a CPU double. A checkpoint is JSON: ``generation`` 0 predicts a
single pixel (IoU 0 on every fixture annotation); each training run bumps the generation, and a trained
checkpoint predicts the annotation exactly (IoU 1) unless ``learns`` is false. The decision values a Job
carries come from ``khai.core.cv.resolved``, exactly as the host resolves them.
"""
import importlib
import json
from copy import deepcopy
from pathlib import Path

import numpy as np
from khai.core.cv.defaults import load
from khai.core.cv.resolved import job_values as resolve_job_values
from khai.op import tasks
from khai.op.datasets import DatasetKind
from khai.op.loader import discover, load_manifest
from khai.op.resolved import Resolved
from khai_data_services.ops.services import snapshot_dataset

# A 2x2 annotation whose uncompressed RLE (column-major) excludes pixel (0, 0).
REGION = {"mask": {"size": [2, 2], "counts": [1, 3]}}


def job_values(overrides=None):
    """Every decision value a Job may carry, resolved from the CV defaults: ``{options, scoring}``."""
    return resolve_job_values(load(overrides))


def resolved(overrides=None):
    """``job_values`` as the worker reads them (``khai.op.resolved.Resolved``)."""
    return Resolved.of(job_values(overrides))


def with_job_values(job, overrides=None):
    """A native PackJob with the decision values a host resolves (``job_values``) merged into its options / scoring."""
    values = job_values(overrides)
    return {**job, "options": {**values["options"], **(job.get("options") or {})},
            "scoring": {**values["scoring"], **(job.get("scoring") or {})}}


FAKE_MGD_PACK = """import json
from pathlib import Path
import numpy as np
from khai_pytorch.ops.pack import ModelPack


class FakeMgdPack(ModelPack):
    \"\"\"CPU stand-in for the network: untrained predicts pixel (0, 0); trained predicts the fixture annotation.\"\"\"
    def load(self, checkpoint):
        self.weights = json.loads(Path(checkpoint).read_text())

    def predict(self, row, image_root):
        height, width = row["grounding"]["regions"][0]["mask"]["size"]
        mask = np.zeros((height, width), dtype=bool)
        mask[0, 0] = True
        trained = self.weights["generation"] and self.weights.get("learns", True)
        return {"mask": ~mask if trained else mask, "no_target": False}

    def train(self, job):
        path = Path(job.output) / "model.pth"
        path.write_text(json.dumps({**self.weights, "generation": self.weights["generation"] + 1}))
        return path
"""


def mgd_fixture_pack(root):
    """The real MGD manifest and khai-op runner with only the network replaced by a CPU double."""
    pack = Path(root) / "pack"
    pack.mkdir()
    manifest = load_manifest(discover()["mask-grounding-dino"])
    manifest.update(entry="pack.py:FakeMgdPack", requirements={"device": "cpu", "modules": ["numpy"]})
    manifest["defaults"] = {**manifest["defaults"], "device": "cpu"}
    (pack / "manifest.json").write_text(json.dumps(manifest, indent=2))
    (pack / "pack.py").write_text(FAKE_MGD_PACK)
    return pack


def mgd_datasets(artifacts, root, format="mgd.referring"):
    """Annotated role snapshots (two samples each) with identical embeddings, so each iteration mines one."""
    datasets = {}
    for index, role in enumerate(("proxy", "mining_pool", "benchmark")):
        data = Path(root) / role
        (data / "images").mkdir(parents=True)
        rows = []
        for image in range(2):
            (data / "images" / f"{image}.jpg").write_text(f"synthetic pixels {role} {image}")
            rows.append({"image_id": index * 100 + image, "file_name": f"{image}.jpg",
                         "grounding": {"expression_id": 0, "sent_id": 0, "expression": "object", "regions": [REGION]},
                         "embedding": [1, 0], "embedding_space": "fixture-v1"})
        (data / "annotations.jsonl").write_text("".join(json.dumps(row) + "\n" for row in rows))
        datasets[role] = snapshot_dataset(artifacts, data, DatasetKind(role, format))
    return datasets


REFERRING = tasks.get("segmentation.referring.v1")
REF = {"uri": "file:///fixture", "sha256": "a" * 64, "schema": "fixture.v1"}
CONTEXT = {"dataset_role": "proxy", "checkpoint": REF, "dataset": REF, "predictions": REF, "protocol": REFERRING.protocol}


def referring_request():
    """Five expressions scored by the real referring task: correct no-target, false presence, false absence,
    a poor mask (IoU 1/3) and an exact mask."""
    pixel = np.zeros((2, 2), dtype=bool)
    pixel[1, 0] = True
    exact = np.ones((2, 2), dtype=bool)
    exact[0, 0] = False
    cases = [([], {"no_target": True}), ([], {"mask": pixel}), ([REGION], {"no_target": True}),
             ([REGION], {"mask": pixel}), ([REGION], {"mask": exact})]
    records = []
    for index, (regions, prediction) in enumerate(cases):
        row = {"image_id": 10, "file_name": "0.jpg",
               "grounding": {"expression_id": index, "sent_id": 0, "expression": f"object {index}", "regions": regions}}
        records.append({"sample_id": REFERRING.sample_id(row), "row": row, "measurement": REFERRING.score(row, prediction)})
    return {"schema_version": 1, "task_profile": REFERRING.id, "context": deepcopy(CONTEXT), "records": records}


class ProbePack:
    """A test pack for runtime-owned tests: the manifest/pack_dir/config scaffolding and the components the
    runtime builds itself (``evaluator``, ``gap_analyzer``, ``data`` — the task's own analyzer by default).
    Components the pack owns (inferencer, trainer, data_enhancer, exporter) are not here: a test that needs one
    is a gear-pack test, not a runtime test."""

    data_module_class = "khai_pytorch.ops.components.data_module.DataModule"
    evaluator_class = "khai_pytorch.ops.components.evaluator.Evaluator"

    def __init__(self, manifest, pack_dir, config):
        self.manifest, self.pack_dir, self.config = manifest, Path(pack_dir), config
        self.model, self.checkpoint, self.resolved, self._components = None, None, None, {}

    def _component_class(self, name):
        if name == "data_module":
            return self.data_module_class
        if name == "evaluator":
            return self.evaluator_class
        if name == "gap_analyzer":
            return tasks.get(self.manifest["tasks"][0]).gap_analyzer
        raise KeyError(name)

    def _component(self, name):
        if name not in self._components:
            cls = self._component_class(name)
            if not isinstance(cls, type):
                module_name, _, class_name = cls.rpartition(".")
                cls = getattr(importlib.import_module(module_name), class_name)
            self._components[name] = cls(self)
        return self._components[name]

    data = property(lambda self: self._component("data_module"))
    evaluator = property(lambda self: self._component("evaluator"))
    gap_analyzer = property(lambda self: self._component("gap_analyzer"))
