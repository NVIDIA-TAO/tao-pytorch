# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""The worker owns identity, sequence boundaries and recovery selection independently of the heads."""
import json
from types import SimpleNamespace

import numpy as np
import pytest
from khai.op import tasks
from khai_pytorch.ops.components.inferencer import prediction_serializer
from khai_pytorch.ops.models.foundationpose.pack import FoundationPosePack
from khai_pytorch.ops.models.foundationpose.scripts.inference import (
    FoundationPoseInferencer,
)


def test_existing_task_serialization_stays_identical():
    """Ensure a registered task keeps its serializer when the pack defines its own."""
    pack = SimpleNamespace(manifest={"tasks": ["segmentation.referring.v1"]},
                           serialize_prediction=lambda *_: {"wrong": True})
    task = tasks.get(pack.manifest["tasks"][0])
    row = {"image_id": 3, "file_name": "a.png", "text": "part"}
    prediction = {"mask": None, "no_target": True}
    assert prediction_serializer(pack)(row, prediction) == {**task.describe(row), **task.serialize(prediction)}


class GeometryPolicy:
    """Supply deterministic poses and diagnostics for registration, tracking and failed recovery."""

    def __init__(self):
        """Start with an empty pose history."""
        self.last_pose = None

    def _result(self, x, accept, resolved, diag):
        """Store an x-translated pose and attach the specified decision and diagnostics."""
        self.last_pose = np.eye(4)
        self.last_pose[0, 3] = x
        return SimpleNamespace(pose=self.last_pose, pose_v1=self.last_pose, status="ok", accept=accept,
                               side_resolved=resolved, diag=diag)

    def register(self, *args, **kwargs):
        """Return an accepted registration with finite sensor evidence."""
        return self._result(1, True, True, {"selected_evidence": {"cost": np.float32(.2)}})

    def track_one(self, *args, **kwargs):
        """Return a track that requests re-registration and carries an infinite evidence cost."""
        return self._result(2, False, None, {"needs_reregistration": True, "evidence": {"cost": np.inf}})

    def recover(self, *args, **kwargs):
        """Return a rejected proposal and retain the previous track."""
        retained = self.last_pose
        proposal = self._result(9, False, True, {"reason": "weak support"})
        self.last_pose = retained
        return proposal, False


def _worker(monkeypatch, mode):
    """Build a worker with synthetic frames and a deterministic geometry policy."""
    pack = SimpleNamespace(
        config={
            "inference": {
                "mode": mode,
                "policy": "fixed",
                "auto_recover": True,
                "registration_iterations": 5,
                "tracking_iterations": 2,
            }
        }
    )
    worker = FoundationPoseInferencer(pack)
    monkeypatch.setattr(worker, "_new_engine", lambda frame: GeometryPolicy())
    monkeypatch.setattr(
        worker,
        "preprocess",
        lambda row, root: {
            "root": root,
            "scene_id": row["scene_id"],
            "im_id": row["im_id"],
            "obj_id": row.get("obj_id", 1),
            "card_file": None,
            "mask": row.get("mask"),
            "K": None,
            "rgb": None,
            "depth": None,
        },
    )
    return worker


def test_guard_keeps_current_track_on_rejected_recovery_without_crossing_scenes(monkeypatch):
    """Check recovery decisions, instance isolation, frame ordering and scene boundaries."""
    worker = _worker(monkeypatch, "track")
    row = {"scene_id": 1, "im_id": 10, "track_id": "A", "mask": True}
    assert worker.predict(row, "data")["action"] == "register"
    # Same CAD and frame, different physical instance.
    assert worker.predict({**row, "track_id": "B"}, "data")["action"] == "register"
    result = worker.predict({**row, "im_id": 11}, "data")
    assert result["action"] == "track" and result["needs_reregistration"]
    assert result["pose"][0][3] == result["pose_v1"][0][3] == 2
    assert result["accept"] is False and result["side_resolved"] is None and result["evidence_checked"]
    assert result["diagnostics"]["recovery"]["replaced"] is False
    assert result["diagnostics"]["evidence"]["cost"] is None
    json.dumps(result, allow_nan=False)
    with pytest.raises(ValueError, match="increasing"):
        worker.predict({**row, "im_id": 11}, "data")
    without_mask = {**row, "im_id": 12, "mask": None}
    assert "recovery" not in worker.predict(without_mask, "data")["diagnostics"]
    with pytest.raises(ValueError, match="current instance mask"):
        worker.predict({**without_mask, "im_id": 13, "recover": True}, "data")
    with pytest.raises(ValueError, match="changed its CAD"):
        worker.predict({**row, "im_id": 14, "obj_id": 2}, "data")
    assert worker.predict({**row, "scene_id": 2}, "data")["action"] == "register"


def test_independent_rows_and_annotation_free_serialization(monkeypatch):
    """Register each row independently and serialize its predicted pose without annotations."""
    worker = _worker(monkeypatch, "register")
    row = {"scene_id": 1, "im_id": 4, "obj_id": 1, "mask": True, "cam_R_m2c": [999], "pose": "ground-truth"}
    for _ in range(2):
        prediction = worker.predict(row, "data")
        output = FoundationPosePack.serialize_prediction(row, prediction)
        assert output["action"] == "register" and output["pose"][0][3] == 1
        assert "cam_R_m2c" not in output and "image_id" not in output
