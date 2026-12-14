# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Small rigid-transform helpers (numpy only)."""
import numpy as np


def skew(v):
    """Return the matrix that computes the cross product of v with another 3D vector."""
    x, y, z = np.asarray(v, dtype=np.float64).reshape(3)
    return np.array([[0., -z, y], [z, 0., -x], [-y, x, 0.]])


def rotvec_to_matrix(w):
    """Rodrigues formula. `w` is an axis scaled by the angle in radians."""
    w = np.asarray(w, dtype=np.float64).reshape(3)
    theta = float(np.linalg.norm(w))
    if theta < 1e-12:
        return np.eye(3) + skew(w)
    k = skew(w / theta)
    return np.eye(3) + np.sin(theta) * k + (1. - np.cos(theta)) * (k @ k)


def matrix_to_rotvec(R):
    """Convert a 3×3 rotation to an axis scaled by its angle in radians."""
    R = np.asarray(R, dtype=np.float64)
    cos = np.clip((np.trace(R) - 1.) * .5, -1., 1.)
    theta = float(np.arccos(cos))
    if theta < 1e-9:
        return np.array([R[2, 1] - R[1, 2], R[0, 2] - R[2, 0], R[1, 0] - R[0, 1]]) * .5
    if np.pi - theta < 1e-6:
        # Near a half turn the antisymmetric part vanishes; use the symmetric part.
        axis = np.sqrt(np.clip((np.diag(R) + 1.) * .5, 0., None))
        i = int(np.argmax(axis))
        signs = np.sign(R[i] + R[:, i])
        signs[i] = 1.
        axis = axis * np.where(signs == 0, 1., signs)
        return axis / np.linalg.norm(axis) * theta
    axis = np.array([R[2, 1] - R[1, 2], R[0, 2] - R[2, 0], R[1, 0] - R[0, 1]]) / (2. * np.sin(theta))
    return axis * theta


def rotation_angle_deg(Ra, Rb):
    """Geodesic angle between two rotations (3x3 or 4x4 inputs)."""
    Ra = np.asarray(Ra, dtype=np.float64)[:3, :3]
    Rb = np.asarray(Rb, dtype=np.float64)[:3, :3]
    cos = (np.sum(Ra * Rb) - 1.) * .5
    return float(np.degrees(np.arccos(np.clip(cos, -1., 1.))))


def make_pose(R, t):
    """Build a 4×4 rigid transform from a rotation matrix and translation vector."""
    T = np.eye(4)
    T[:3, :3] = R
    T[:3, 3] = np.asarray(t, dtype=np.float64).reshape(3)
    return T


def inverse(T):
    """Invert a 4×4 rigid transform using the transpose of its rotation."""
    T = np.asarray(T, dtype=np.float64)
    out = np.eye(4)
    out[:3, :3] = T[:3, :3].T
    out[:3, 3] = -T[:3, :3].T @ T[:3, 3]
    return out


def rotation_about_point(R, point):
    """4x4 transform that applies rotation `R` about `point`."""
    point = np.asarray(point, dtype=np.float64).reshape(3)
    return make_pose(R, point - R @ point)


def project_to_rotation(R):
    """Nearest proper rotation (annotations are sometimes rounded)."""
    u, _, vt = np.linalg.svd(np.asarray(R, dtype=np.float64)[:3, :3])
    d = np.sign(np.linalg.det(u @ vt))
    return u @ np.diag([1., 1., d]) @ vt


def transform_points(T, pts):
    """Apply a rigid transform to points with XYZ coordinates on the last axis."""
    T = np.asarray(T, dtype=np.float64)
    return np.asarray(pts, dtype=np.float64) @ T[:3, :3].T + T[:3, 3]
