# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Pose estimates and measurement diagnostics returned by the inference fixes."""
import numpy as np


class PoseResult:
    """Store the reported and original v1 poses in the original CAD-to-camera frame."""

    def __init__(self, pose, pose_v1, status, accept, diag, poses_in=None, poses_out=None):
        """Record the decision and optional candidate poses before and after depth refinement."""
        self.pose = np.asarray(pose, dtype=np.float64).reshape(4, 4)
        self.pose_v1 = np.asarray(pose_v1, dtype=np.float64).reshape(4, 4)
        self.status = status
        self.accept = bool(accept)
        self.diag = diag
        self.poses_in = poses_in
        self.poses_out = poses_out

    @property
    def side_resolved(self):
        """Return whether measurements resolved the side, or None if no side was tested."""
        side = self.diag.get("side")
        return None if side is None else bool(side["resolved"])
