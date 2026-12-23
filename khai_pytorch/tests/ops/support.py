# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Shared CPU fixtures for the pack suites.

The fake Mask Grounding DINO pack keeps the real manifest, khai-op runner and referring task (data format,
scoring, gap analysis); only the network is a CPU double. A checkpoint is JSON: ``generation`` 0 predicts a
single pixel (IoU 0 on every fixture annotation); each training run bumps the generation, and a trained
checkpoint predicts the annotation exactly (IoU 1) unless ``learns`` is false. The decision values a Job
carries come from ``khai.core.cv.resolved``, exactly as the host resolves them.
"""
import json
from pathlib import Path

from khai.core.cv.defaults import load
from khai.core.cv.resolved import job_values as resolve_job_values
from khai.core.cv.schema import canonical_role
from khai.core.cv.vocab import ArtifactSchema
from khai.core.cv.workflows.declarations import installed
from khai.op.components.data import read_jsonl
from khai.op.container import gear_declarations
from khai.op.datasets import DatasetKind, get_format
from khai.op.documents import SCHEMA_VERSION
from khai.op.loader import discover, load_manifest
from khai.op.registry import contracts
from khai.op.resolved import Resolved

# A 2x2 annotation whose uncompressed RLE (column-major) excludes pixel (0, 0).
REGION = {"mask": {"size": [2, 2], "counts": [1, 3]}}


def snapshot_dataset(artifacts, root, kind):
    """A prepared dataset directory as a ``khai.dataset.v1`` snapshot (its manifest and every file a row
    references): the fixture these suites stage, in the form the data stack's ``snapshot`` service writes."""
    layout = get_format(kind.format)
    root = Path(root).expanduser().resolve()
    names = {layout.manifest}
    for row in read_jsonl(root / layout.manifest):
        names.update(layout.assets(row))
    files = {name: artifacts.put_file(root / name, ArtifactSchema.DATASET_FILE) for name in sorted(names)}
    return artifacts.put_json({"schema_version": SCHEMA_VERSION, "role": canonical_role(kind.role), "format": kind.format,
                               "manifest": layout.manifest, "files": files}, ArtifactSchema.DATASET)


def job_values(overrides=None):
    """Every decision value a Job may carry, resolved from the CV defaults: ``{options, scoring}``."""
    with installed(gear_declarations()):  # each gear's default method per module
        return resolve_job_values(load(overrides), methods=contracts())


def resolved(overrides=None):
    """``job_values`` as the worker reads them (``khai.op.resolved.Resolved``)."""
    return Resolved.of(job_values(overrides))


# The hybrid_mining params a host resolves from the data stack's declared defaults. The method and its contract are
# the data stack's, so a suite of this stack states the choice a ``score`` Job carries instead of resolving it.
HYBRID_MINING = {"max_samples": 100, "neighbors_per_query": 5, "candidate_multiplier": 10, "min_similarity": 0.8,
                 "hard_min_similarity": 0.6, "similarity_step": 0.05, "duplicate_similarity": 0.995,
                 "exploration_fraction": 0.3, "diversity_weight": 0.2, "chunk_size": 256}


def mining_values(name, params):
    """``job_values`` with the mining method a Job carries: ``name`` and its complete ``params``."""
    values = job_values()
    methods = {**values["options"]["methods"], "mining": {"name": name, "params": dict(params)}}
    return {**values, "options": {**values["options"], "methods": methods}}


def hybrid_values(**changes):
    """``mining_values`` for ``hybrid_mining``: the recorded params with ``changes`` on top."""
    return mining_values("hybrid_mining", {**HYBRID_MINING, **changes})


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
