# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Combine independent registrations of one static object in a fixed camera frame."""
import numpy as np

from khai_pytorch.ops.models.foundationpose.inference.se3 import (
    make_pose,
    matrix_to_rotvec,
    rotvec_to_matrix,
)


def vote_static(poses, symmetry, pts, diameter, tolerance):
    """Average the largest group agreeing within a metric surface-displacement tolerance.

    Poses are original-CAD-to-camera transforms. Points are in the original CAD frame.
    All observations must share a camera frame and the same physical object pose.
    """
    poses = np.asarray(poses, dtype=np.float64)
    if poses.ndim != 3 or poses.shape[1:] != (4, 4) or not len(poses) or not np.isfinite(poses).all():
        raise ValueError("Expected a nonempty array of finite 4x4 poses")
    if not np.isfinite(tolerance) or tolerance < 0 or not np.isfinite(diameter) or diameter <= 0:
        raise ValueError("Expected a nonnegative tolerance and a positive diameter in metres")
    distances = np.stack([symmetry.displacement_to(poses, pose, pts, diameter) for pose in poses])
    neighbors = distances <= tolerance
    # Always count the reference observation, including at exactly zero tolerance.
    np.fill_diagonal(neighbors, True)
    leader = int(neighbors.sum(axis=1).argmax())
    members = np.flatnonzero(neighbors[leader])
    reference = poses[leader]
    aligned = [symmetry.closest_to(poses[i], reference)[0] for i in members]
    rotations = [matrix_to_rotvec(reference[:3, :3].T @ pose[:3, :3]) for pose in aligned]
    mean = make_pose(reference[:3, :3] @ rotvec_to_matrix(np.mean(rotations, axis=0)),
                     np.mean([pose[:3, 3] for pose in aligned], axis=0))
    return mean, {
        "n": len(poses),
        "support": len(members),
        "support_fraction": len(members) / len(poses),
        "members": members.tolist(),
    }
