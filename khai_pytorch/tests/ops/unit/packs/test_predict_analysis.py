# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""The predict component's analysis request: it names the proxy snapshot, so a gap analysis that shows the images to a VLM
(``astra_attribute``) is staged with them, and with the retrieval scoring option ``trace_depth`` each query's measurement
carries its ranking. The evaluate component returns the same request about the proxy, its records by reference, and each
row's embedding, so a round analyzes and mines from the evaluation without predicting again."""
import json

import numpy as np
import pytest
from khai.core.cv.vocab import ArtifactSchema
from khai.op.datasets import DatasetKind
from khai.op.jobs.jobs import JobArtifacts, JobContext
from khai_pytorch.ops.operations import EvaluateOp, PredictOp
from khai_pytorch.ops.runtime import bind
from PIL import Image
from siglip2_support import single_thread, staged_model  # noqa: F401
from support import resolved, snapshot_dataset

FORMAT = "retrieval.identities"


@pytest.mark.parametrize("staged_model", ["fixed"], indirect=True)
@pytest.mark.parametrize("scoring", [None, {"trace_depth": 2}])
def test_the_analysis_request_names_the_proxy_snapshot_and_trace_depth_ranks_each_query(staged_model, tmp_path, scoring):
    artifacts = JobArtifacts(tmp_path / "inputs", tmp_path / "outputs")
    data = tmp_path / "proxy"
    (data / "images").mkdir(parents=True)
    rows = []
    for index in range(4):
        Image.new("RGB", (8, 8), (60 * index, 255 - 60 * index, 90)).save(data / f"images/{index}.png")
        rows.append({"sample_id": str(index), "file_name": f"{index}.png", "identity": str(index % 2)})
    (data / "annotations.jsonl").write_text("".join(json.dumps(row) + "\n" for row in rows))
    proxy = snapshot_dataset(artifacts, data, DatasetKind("proxy", FORMAT))
    checkpoint = artifacts.put_file(staged_model.checkpoint, ArtifactSchema.CHECKPOINT)
    config = json.loads(json.dumps(staged_model.configuration(), default=str))
    component = PredictOp(bind({"model": "siglip2-pas", "pack": "siglip2-pas", "config": config, "options": {}}))
    request = {"schema_version": 1, "checkpoint": checkpoint, "dataset": proxy, **({"scoring": scoring} if scoring else {})}
    workspace = tmp_path / "workspace"
    workspace.mkdir()

    analysis = component.invoke_with_context(request, JobContext(artifacts, workspace, resolved=resolved()))["analysis_request"]

    assert analysis["context"]["snapshot"] == proxy
    ranked = [record["measurement"] for record in analysis["records"] if "top_ids" in record["measurement"]]
    if scoring is None:
        assert ranked == []  # trace_depth 0: the measurements are unchanged
    else:
        assert len(ranked) == len(rows)
        assert all(0 < len(m["top_ids"]) <= 2 and m["gt_ids"] for m in ranked)


@pytest.mark.parametrize("staged_model", ["fixed"], indirect=True)
def test_the_proxy_evaluation_returns_the_analysis_request_by_reference_and_each_rows_embedding(staged_model, tmp_path):
    artifacts = JobArtifacts(tmp_path / "inputs", tmp_path / "outputs")
    data = tmp_path / "proxy"
    (data / "images").mkdir(parents=True)
    rows = []
    for index in range(4):
        Image.new("RGB", (8, 8), (60 * index, 255 - 60 * index, 90)).save(data / f"images/{index}.png")
        rows.append({"sample_id": str(index), "file_name": f"{index}.png", "identity": str(index % 2)})
    (data / "annotations.jsonl").write_text("".join(json.dumps(row) + "\n" for row in rows))
    checkpoint = artifacts.put_file(staged_model.checkpoint, ArtifactSchema.CHECKPOINT)
    config = json.loads(json.dumps(staged_model.configuration(), default=str))
    component = EvaluateOp(bind({"model": "siglip2-pas", "pack": "siglip2-pas", "config": config, "options": {}}))

    def evaluate(role):
        dataset = snapshot_dataset(artifacts, data, DatasetKind(role, FORMAT))
        workspace = tmp_path / f"workspace-{role}"
        workspace.mkdir()
        request = {"schema_version": 1, "checkpoint": checkpoint, "dataset": dataset, "dataset_role": role,
                   **({"round": 2} if role == "proxy" else {})}
        return dataset, component.invoke_with_context(request, JobContext(artifacts, workspace, resolved=resolved()))

    proxy, result = evaluate("proxy")
    vectors = np.load(artifacts.path(result["embeddings"]))
    assert vectors.shape[0] == len(rows) and np.allclose(np.linalg.norm(vectors, axis=1), 1, atol=1e-5)
    analysis = result["analysis_request"]
    assert "records" not in analysis   # by reference: the context's dataset rows and predictions
    assert analysis["iteration"] == 2  # the Job's round is the report's iteration
    context = analysis["context"]
    assert (context["snapshot"], context["predictions"], context["embeddings"]) == (
        proxy, result["predictions"], result["embeddings"])
    assert [m["sample_id"] for m in artifacts.read_json(context["predictions"])] == [row["sample_id"] for row in rows]
    _, benchmark = evaluate("benchmark")
    assert "analysis_request" not in benchmark and benchmark["embeddings"] is not None
