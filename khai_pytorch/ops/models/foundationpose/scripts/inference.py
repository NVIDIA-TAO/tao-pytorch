# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Unscored RGB-D registration and ordered instance tracking for the native KHAI worker."""
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch

from khai_pytorch.ops.components.inferencer import Inferencer
from khai_pytorch.ops.models.foundationpose.inference import (
    FixConfig,
    FixedFoundationPose,
    SymmetryCard,
    SymmetryGroup,
)
from khai_pytorch.ops.models.foundationpose.inference.runtime import (
    FoundationPoseRuntime,
)
from khai_pytorch.ops.scripts import operation_cli


@dataclass
class _Track:
    """Inference state for one object instance in a scene."""

    engine: object
    obj_id: int
    card_file: Path | None
    im_id: int = -1


def _json_value(value):
    """Record unavailable diagnostic numbers as null for strict JSON writers."""
    if isinstance(value, dict):
        return {key: _json_value(item) for key, item in value.items()}
    if isinstance(value, (tuple, list)):
        return [_json_value(item) for item in value]
    if isinstance(value, (np.generic, np.ndarray, torch.Tensor)):
        return _json_value(value.tolist())
    if isinstance(value, float) and not np.isfinite(value):
        return None
    return value


def _pose(value):
    """Return a finite 4×4 object-to-camera matrix as a JSON array."""
    array = np.asarray(value, dtype=np.float64)
    if array.shape != (4, 4) or not np.isfinite(array).all():
        raise ValueError("FoundationPose returned an invalid object-to-camera matrix")
    return array.tolist()


class FoundationPoseInferencer(Inferencer):
    """Independent registrations by default; temporal state is scoped to one dataset, scene and track."""

    def __init__(self, pack):
        """Read the inference settings and initialize the track and symmetry-card caches."""
        super().__init__(pack)
        self.settings = self.config["inference"]
        self.scene = None
        self.tracks = {}
        self.cards = {}

    def _new_engine(self, frame):
        """Create a v1 estimator and apply the configured symmetry policy."""
        runtime = FoundationPoseRuntime(self.model, frame["mesh"], device=self.pack.device,
                                       chunk_size=self.settings["chunk_size"])
        if self.settings["policy"] == "v1":
            return runtime

        config = FixConfig.from_mapping(self.settings["fix_options"])
        source = self.settings["symmetry"]
        key = (frame["root"], frame["obj_id"], frame["card_file"])
        if frame["card_file"] is not None:
            if key not in self.cards:
                self.cards[key] = SymmetryCard.load(frame["card_file"])
            symmetry = self.cards[key]
        elif source == "bop":
            symmetry = SymmetryGroup.from_bop(frame["model_info"])
        elif source == "none":
            symmetry = None
        elif source == "cad":
            symmetry = self.cards.get(key, "cad")
        else:
            symmetry = source
        fixed = FixedFoundationPose(runtime, symmetry=symmetry, config=config)
        if source == "cad" and frame["card_file"] is None:
            self.cards[key] = fixed.card
        return fixed

    def _track(self, frame, row):
        """Create a registration track or retrieve the instance track after checking frame order and identity."""
        if self.settings["mode"] == "register":
            return _Track(self._new_engine(frame), frame["obj_id"], frame["card_file"])
        track_id = row.get("track_id")
        if type(track_id) not in (str, int) or track_id == "":
            raise ValueError("Tracking requires a stable string or integer track_id for each physical instance")
        scene = (frame["root"], frame["scene_id"])
        if scene != self.scene:
            self.tracks.clear()
            self.scene = scene
        track = self.tracks.get(track_id)
        if track is None:
            track = _Track(self._new_engine(frame), frame["obj_id"], frame["card_file"])
            self.tracks[track_id] = track
        if frame["im_id"] <= track.im_id:
            raise ValueError(f"Track {track_id!r} requires strictly increasing image IDs within scene {frame['scene_id']}")
        if frame["obj_id"] != track.obj_id or (frame["card_file"] is not None and frame["card_file"] != track.card_file):
            raise ValueError(f"Track {track_id!r} changed its CAD model or symmetry card within a scene")
        return track

    @torch.inference_mode()
    def predict(self, row, image_root):
        """Estimate the instance pose for one RGB-D frame and return the action and diagnostics."""
        frame = self.preprocess(row, image_root)
        track = self._track(frame, row)
        fixed = self.settings["policy"] == "fixed"
        engine = track.engine
        previous = engine.last_pose if fixed else engine.pose_last
        mask = frame["mask"]
        explicit = row.get("recover", False)
        if type(explicit) is not bool:
            raise ValueError("recover must be a boolean")
        if explicit and (not fixed or previous is None or mask is None):
            raise ValueError("Guarded recovery requires a previous fixed-policy track and a current instance mask")
        K, rgb, depth = frame["K"], frame["rgb"], frame["depth"]
        registration_iterations = self.settings["registration_iterations"]
        tracking = self.settings["mode"] == "track" and previous is not None
        if tracking:
            arguments = {"ob_mask": mask} if fixed else {}
            result = engine.track_one(rgb, depth, K, iteration=self.settings["tracking_iterations"], **arguments)
            action = "track"
        else:
            if mask is None:
                raise ValueError("Registration requires mask_file or a gt_id selecting a BOP visibility mask")
            result = engine.register(K, rgb, depth, mask, iteration=registration_iterations)
            action = "register"

        if fixed:
            recovery = None
            requested = bool(result.diag.get("needs_reregistration", False))
            if tracking and (explicit or (requested and self.settings["auto_recover"] and mask is not None)):
                fresh, replaced = engine.recover(K, rgb, depth, mask, iteration=registration_iterations)
                recovery = {
                    "replaced": bool(replaced),
                    "status": fresh.status,
                    "accept": fresh.accept,
                    "diagnostics": fresh.diag,
                }
                if replaced:
                    result = fresh
                    action = "recover"
            diagnostics = dict(result.diag)
            evidence_checked = any(diagnostics.get(key) is not None for key in ("selected_evidence", "evidence"))
            if recovery is not None:
                diagnostics["recovery"] = recovery
            prediction = {
                "pose": _pose(result.pose),
                "pose_v1": _pose(result.pose_v1),
                "status": result.status,
                "accept": result.accept,
                "side_resolved": result.side_resolved,
                "needs_reregistration": bool(
                    diagnostics.get("needs_reregistration", False) or engine.last_pose is None
                ),
                "evidence_checked": evidence_checked,
                "diagnostics": _json_value(diagnostics),
            }
        else:
            active = engine.pose_last is not None
            pose = _pose(result)
            prediction = {
                "pose": pose,
                "pose_v1": pose,
                "status": "ok" if active else "insufficient_depth",
                "accept": None,
                "side_resolved": None,
                "needs_reregistration": not active,
                "evidence_checked": False,
                "diagnostics": {},
            }
        track.im_id = frame["im_id"]
        return {"action": action, **prediction}


def main(argv=None):
    """Run the FoundationPose inference operation from the command line."""
    operation_cli(Path(__file__).resolve().parents[1], "infer", argv)


if __name__ == "__main__":
    main()
