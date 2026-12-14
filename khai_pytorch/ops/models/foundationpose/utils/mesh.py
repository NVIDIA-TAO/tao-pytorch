# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Mesh measurements shared by BOP export and CAD symmetry analysis."""

import numpy as np
from scipy.spatial import ConvexHull, QhullError
from scipy.spatial.distance import cdist


def mesh_diameter(vertices):
    """Return the largest Euclidean distance between vertices in their input units."""
    points = np.asarray(vertices, dtype=np.float64)
    if points.ndim != 2 or points.shape[1] != 3 or not len(points) or not np.isfinite(points).all():
        raise ValueError("Mesh vertices must be a nonempty array of finite 3D points")
    try:
        hull = points[ConvexHull(points).vertices]
    except QhullError:
        # A flat or collinear mesh may have no 3D hull. Its extreme vertices still count.
        hull = points
    # Keep pairwise distances in blocks, including every vertex that can realize the diameter.
    return float(max(cdist(hull[start:start + 128], hull).max() for start in range(0, len(hull), 128)))
