# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Recognize rotational symmetries from pose hypotheses and a CAD mesh using NumPy and SciPy.

Two poses of the same observation propose an object-frame transform, inv(A) @ B.
Point-to-plane ICP refines it on the mesh. Surface coverage around the candidate
axis determines whether to accept a continuous rotation or a finite cyclic group.
"""
import time

import numpy as np
from scipy import ndimage
from scipy.spatial import cKDTree

from khai_pytorch.ops.models.foundationpose.inference.se3 import (
    inverse,
    make_pose,
    matrix_to_rotvec,
    project_to_rotation,
    rotation_about_point,
    rotation_angle_deg,
    rotvec_to_matrix,
)
from khai_pytorch.ops.models.foundationpose.inference.symmetry import SymmetryGroup

# Spin angles that are not a multiple of 360/n for any small n: a part that maps onto itself
# under all of them is a solid of revolution.
GENERIC_ANGLES_DEG = (23., 47., 77., 107., 139., 163.)
# Threads for nearest-neighbour searches (-1: all cores). Set to 1 when several CADs are
# examined in parallel processes.
WORKERS = -1


def surface_samples(vertices, faces, n, seed=0):
    """`n` points drawn uniformly over the mesh surface, with the normal of their triangle."""
    vertices = np.asarray(vertices, dtype=np.float64)
    faces = np.asarray(faces, dtype=np.int64)
    a, b, c = vertices[faces[:, 0]], vertices[faces[:, 1]], vertices[faces[:, 2]]
    face_normals = np.cross(b - a, c - a)
    double_areas = np.linalg.norm(face_normals, axis=1)
    nondegenerate = double_areas > 1e-18
    a, b, c = a[nondegenerate], b[nondegenerate], c[nondegenerate]
    face_normals, double_areas = face_normals[nondegenerate], double_areas[nondegenerate]
    rng = np.random.RandomState(seed)
    face_indices = rng.choice(len(double_areas), size=int(n), p=double_areas / double_areas.sum())
    u, w = rng.rand(int(n)), rng.rand(int(n))
    flip = u + w > 1.
    u[flip], w[flip] = 1. - u[flip], 1. - w[flip]
    origins = a[face_indices]
    points = origins + u[:, None] * (b[face_indices] - origins) + w[:, None] * (c[face_indices] - origins)
    return points, face_normals[face_indices] / double_areas[face_indices, None]


def surface_centroid(vertices, faces):
    """Area-weighted centroid of the surface and its total area (exact, not sampled)."""
    vertices = np.asarray(vertices, dtype=np.float64)
    faces = np.asarray(faces, dtype=np.int64)
    a, b, c = vertices[faces[:, 0]], vertices[faces[:, 1]], vertices[faces[:, 2]]
    face_areas = .5 * np.linalg.norm(np.cross(b - a, c - a), axis=1)
    total_area = face_areas.sum()
    return ((a + b + c) / 3. * face_areas[:, None]).sum(0) / total_area, float(total_area)


class SelfMap:
    """One question about a CAD: where does its surface land after a rigid transform?"""

    def __init__(self, vertices, faces, diameter, tolerance, n_query=8000, max_target=400000, seed=0):
        """Sample the query and target surfaces and index the targets for nearest-neighbour searches."""
        self.diameter = float(diameter)
        self.centroid, self.area = surface_centroid(vertices, faces)
        # Dense enough that the nearest sample stands in for the surface: spacing about a third
        # of the tolerance (capped, so a very fine tolerance on a large part stays affordable).
        n_target = int(np.clip(9. * self.area / tolerance ** 2, 20000, max_target))
        self.target, self.target_normals = surface_samples(vertices, faces, n_target, seed)
        self.query, _ = surface_samples(vertices, faces, n_query, seed + 1)
        self.tree = cKDTree(self.target)
        sampling_distances = self.tree.query(self.query)[0]
        self.floor_p99 = float(np.percentile(sampling_distances, 99))
        # If the cap left the sampling coarser than intended, do not blame the part for it.
        self.tolerance = float(max(tolerance, 1.5 * self.floor_p99))
        self._field = None

    def distances(self, S):
        """Distance from each moved surface sample to the surface, capped at a fifth of the
        diameter (the cap only bounds the search; anything that far is simply "off the part")."""
        S = np.asarray(S, dtype=np.float64)
        cap = .2 * self.diameter
        return np.minimum(self._nearest(self.query @ S[:3, :3].T + S[:3, 3], cap)[0], cap)

    def _nearest(self, points, bound):
        """Return distances and indices of nearest target samples within the search bound."""
        try:
            return self.tree.query(points, distance_upper_bound=bound, workers=WORKERS)
        except TypeError:        # older scipy: no `workers`
            return self.tree.query(points, distance_upper_bound=bound)

    def deviation(self, S):
        """Summarize coverage and capped surface distances in millimetres after a transform."""
        distances = self.distances(S)
        return {
            "coverage": float((distances <= self.tolerance).mean()),
            "median_mm": float(1000.0 * np.median(distances)),
            "p95_mm": float(1000.0 * np.percentile(distances, 95)),
            "p99_mm": float(1000.0 * np.percentile(distances, 99)),
            "max_mm": float(1000.0 * distances.max()),
        }

    def coverage(self, S):
        """Share of the moved surface that lands on the surface within tolerance. The search is
        bounded by the tolerance itself: points that land far away cost almost nothing."""
        S = np.asarray(S, dtype=np.float64)
        moved_points = self.query @ S[:3, :3].T + S[:3, 3]
        distances, _ = self._nearest(moved_points, self.tolerance * (1. + 1e-9))
        return float((distances <= self.tolerance).mean())

    # ---- coarse distance field (for ranking many hypotheses cheaply) -------------------
    @property
    def field(self):
        """Distance to the surface on a voxel grid: (values, origin, voxel size). About one
        voxel accurate; used only to rank hypotheses, never to accept one."""
        if self._field is None:
            origin = self.target.min(axis=0) - .12 * self.diameter
            upper_bound = self.target.max(axis=0) + .12 * self.diameter
            extent = upper_bound - origin
            voxel_size = float(extent.max() / 128.)
            shape = np.ceil(extent / voxel_size).astype(int) + 1
            empty_voxels = np.ones(shape, dtype=bool)
            voxel_indices = np.floor((self.target - origin) / voxel_size).astype(int)
            empty_voxels[tuple(voxel_indices.T)] = False
            distances = ndimage.distance_transform_edt(empty_voxels, sampling=voxel_size)
            self._field = (distances.astype(np.float32), origin, voxel_size)
        return self._field

    def field_distance(self, points):
        """Approximate distance to the surface for many points: the value of the voxel each
        falls in (outside the grid: the nearest border voxel)."""
        values, origin, voxel_size = self.field
        points = np.asarray(points, dtype=np.float64).reshape(-1, 3)
        voxel_indices = np.floor((points - origin) / voxel_size).astype(np.int64)
        np.clip(voxel_indices, 0, np.asarray(values.shape) - 1, out=voxel_indices)
        return values[tuple(voxel_indices.T)]

    def refine(self, S0, iterations=30, n_points=3000, gate_frac=.10):
        """Register the CAD onto itself, starting from S0 (damped point-to-plane ICP about the centroid).

        Returns the refined rigid transform, or None when the moved surface no longer overlaps
        the model. Directions the geometry does not constrain (the spin of a solid of
        revolution) are left where S0 put them.
        """
        transform = np.array(S0, dtype=np.float64)
        centroid = self.centroid
        source = self.query[:n_points]
        final_gate = max(3. * self.tolerance, .01 * self.diameter)
        initial_gate = max(gate_frac * self.diameter, final_gate)
        for iteration in range(iterations):
            moved = source @ transform[:3, :3].T + transform[:3, 3]
            gate = initial_gate * (final_gate / initial_gate) ** (iteration / max(1, iterations - 1))
            distances, indices = self._nearest(moved, gate)
            matched = np.isfinite(distances)
            if matched.sum() < .3 * len(source):
                return None
            target_indices = indices[matched]
            normals = self.target_normals[target_indices]
            targets = self.target[target_indices]
            matched_points = moved[matched]
            residuals = np.einsum("ij,ij->i", targets - matched_points, normals)
            jacobian = np.hstack([np.cross(matched_points - centroid, normals), normals])
            normal_matrix = jacobian.T @ jacobian
            normal_matrix[np.diag_indices(6)] += 1e-3 * np.diag(normal_matrix) + 1e-12
            delta = np.linalg.solve(normal_matrix, jacobian.T @ residuals)
            rotation_step = rotvec_to_matrix(delta[:3])
            transform = make_pose(rotation_step, centroid - rotation_step @ centroid + delta[3:]) @ transform
            transform[:3, :3] = project_to_rotation(transform[:3, :3])
            if np.linalg.norm(delta[:3]) < 1e-5 and np.linalg.norm(delta[3:]) < 1e-3 * self.tolerance:
                break
        return transform

    def examine(self, S0, orders, min_coverage):
        """What symmetry, if any, does the hypothesis S0 point to?

        Returns a dict with `kind` in {"none", "cyclic", "continuous"} and the measurements
        behind it. Only the axis is taken from the hypothesis; the turn angles are tested.
        """
        hypothesis_angle_deg = rotation_angle_deg(S0, np.eye(3))
        result = {"kind": "none", "hypothesis_angle_deg": hypothesis_angle_deg, "tolerance_mm": 1000. * self.tolerance}
        refined = self.refine(S0)
        if refined is None:
            return dict(result, reason="the_cad_does_not_overlap_itself_near_this_transform")
        rotation = refined[:3, :3]
        rotation_vector = matrix_to_rotvec(rotation)
        angle_rad = np.linalg.norm(rotation_vector)
        angle_deg = float(np.degrees(angle_rad))
        result.update(refined_angle_deg=angle_deg, moved_by_refinement_deg=rotation_angle_deg(refined, S0))
        if angle_deg < max(5., .5 * hypothesis_angle_deg):
            return dict(result, reason="self_registration_falls_back_to_the_identity")
        axis = rotation_vector / angle_rad
        # Axis point: the surface centroid, or the fixed line of the refined transform when that fits better.
        axis_points = [self.centroid]
        if angle_deg >= 30.:
            fixed_point_matrix = np.eye(3) - rotation
            axis_points.append(np.linalg.solve(fixed_point_matrix.T @ fixed_point_matrix + 1e-9 * np.eye(3),
                                               fixed_point_matrix.T @ refined[:3, 3] + 1e-9 * self.centroid))
        coverages = [self.coverage(rotation_about_point(rotation, point)) for point in axis_points]
        axis_point = axis_points[int(np.argmax(coverages))]
        result.update(axis=axis.tolist(), point_m=axis_point.tolist(), refined_coverage=float(max(coverages)))

        def turn(angle_deg):
            """Build a rotation of the given angle about the refined axis line."""
            return rotation_about_point(rotvec_to_matrix(axis * np.radians(angle_deg)), axis_point)

        spin_coverages = []
        for spin_angle in GENERIC_ANGLES_DEG:      # stop at the first spin angle that fails
            spin_coverages.append(self.coverage(turn(spin_angle)))
            if spin_coverages[-1] < min_coverage:
                break
        result["spin_coverage_min"] = float(min(spin_coverages))
        if result["spin_coverage_min"] >= min_coverage:
            return dict(result, kind="continuous")
        coverage_by_order = {int(order): self.coverage(turn(360. / order)) for order in orders}
        result["coverage_by_order"] = coverage_by_order
        # A turn of order n is a symmetry only if every multiple of 360/n is one. On a small part
        # (tolerance floor) a turn a few degrees off a true one passes on its own: 360/13 next to
        # a real 360/12. So the highest order whose every multiple passes is taken.
        candidate_orders = (order for order, coverage in coverage_by_order.items() if coverage >= min_coverage)
        for order in sorted(candidate_orders, reverse=True):
            worst_coverage = coverage_by_order[order]
            for multiple in range(2, order):
                worst_coverage = min(worst_coverage, self.coverage(turn(360. * multiple / order)))
                if worst_coverage < min_coverage:
                    break
            if worst_coverage >= min_coverage:
                return dict(result, kind="cyclic", order=order, coverage=worst_coverage)
        return dict(result, reason="no_turn_about_this_axis_maps_the_cad_onto_itself")


def _parallel(a, b, deg=3.):
    """Test whether two unit axes are parallel within the given angle, ignoring their sign."""
    return abs(float(np.dot(a, b))) >= np.cos(np.radians(deg))


class SymmetryLearner:
    """Collects confirmed symmetries of one CAD and exposes them as a `SymmetryGroup`."""

    def __init__(self, vertices, faces, diameter, cfg):
        """Initialize an empty symmetry group for the given mesh and detection settings."""
        self._mesh = (np.asarray(vertices, dtype=np.float64), np.asarray(faces, dtype=np.int64))
        self.key = (len(self._mesh[0]), len(self._mesh[1]), float(diameter), float(self._mesh[0].sum()))
        self.diameter = float(diameter)
        self.cfg = cfg
        self._map = None
        self.cyclic = []          # dicts: axis, point, order, coverage
        self.continuous = None    # dict: axis, point, spin_coverage_min
        self.group = SymmetryGroup.none()
        self._rejected = []       # hypotheses the CAD refused
        self.log = []

    # ---- geometry (built on first use; reused across runs on the same CAD) -------
    @property
    def selfmap(self):
        """Return the mesh surface index, building it on first use."""
        if self._map is None:
            tol = max(self.cfg.autosym_tolerance_frac * self.diameter, self.cfg.autosym_tolerance_min)
            self._map = SelfMap(*self._mesh, self.diameter, tol, self.cfg.autosym_query_points)
        return self._map

    def share_geometry(self, other):
        """Reuse the sampled surface of an earlier learner for the same CAD (what was learned is not carried over)."""
        if (other is not None and other.key == self.key and other._map is not None
                and all(np.array_equal(old, new) for old, new in zip(other._mesh, self._mesh))):
            self._map = other._map

    # ---- queries ---------------------------------------------------------------
    def residual_deg(self, S0):
        """Rotation left in S0 after removing the nearest known symmetry."""
        return self.group.closest_to(np.asarray(S0, dtype=np.float64), np.eye(4))[1]["angle_deg"]

    def test_pair(self, pose_a, pose_b, source=""):
        """Hypothesis from two cam_T_obj poses of the same frame: pose_b = pose_a @ S0."""
        return self.test_transform(inverse(pose_a) @ np.asarray(pose_b, dtype=np.float64), source)

    def test_transform(self, S0, source=""):
        """Check a symmetry hypothesis against known symmetries and the CAD, and return its verdict."""
        cfg = self.cfg
        S0 = np.asarray(S0, dtype=np.float64)
        record = {"source": source, "angle_deg": rotation_angle_deg(S0, np.eye(3))}
        if record["angle_deg"] < cfg.autosym_min_angle_deg:
            return dict(record, verdict="below_threshold")
        if self.residual_deg(S0) < cfg.autosym_min_angle_deg:
            return dict(record, verdict="known")
        if any(rotation_angle_deg(S0, rejected) < cfg.autosym_retest_deg for rejected in self._rejected):
            return dict(record, verdict="not_symmetric", cached=True)
        start_time = time.time()
        found = self.selfmap.examine(S0, cfg.autosym_orders, cfg.autosym_min_coverage)
        record["cad"] = found
        record["seconds"] = time.time() - start_time
        if found["kind"] == "none" or not self._add(found):
            self._rejected.append(S0)
            record["verdict"] = "not_symmetric"
        elif self.residual_deg(S0) < cfg.autosym_min_angle_deg:
            record["verdict"] = "learned"
        else:
            # The CAD has a symmetry about this axis, but not the turn that was observed.
            self._rejected.append(S0)
            record["verdict"] = "learned_other"
        record["group"] = self.group.label
        self.log.append(record)
        return record

    # ---- building the group ------------------------------------------------------
    def _add(self, found):
        """Keep the proposed symmetry only if the resulting group passes the CAD coverage test."""
        previous_cyclic = [dict(symmetry) for symmetry in self.cyclic]
        previous_continuous = None if self.continuous is None else dict(self.continuous)
        axis, point = np.asarray(found["axis"]), np.asarray(found["point_m"])
        if found["kind"] == "continuous":
            if self.continuous is not None and not _parallel(axis, self.continuous["axis"]):
                return False      # two axes of revolution (a ball): not representable, and nothing to disambiguate
            if self.continuous is None:
                self.continuous = {"axis": axis, "point": point, "spin_coverage_min": found["spin_coverage_min"]}
        else:
            matching_symmetry = next((symmetry for symmetry in self.cyclic if _parallel(axis, symmetry["axis"])), None)
            if matching_symmetry is not None:
                matching_symmetry["order"] = int(np.lcm(matching_symmetry["order"], found["order"]))
            else:
                self.cyclic.append(
                    {
                        "axis": axis,
                        "point": point,
                        "order": int(found["order"]),
                        "coverage": found["coverage"],
                    }
                )
        group = self._build()
        # Every element of the closed group must itself map the CAD onto itself.
        valid_group = group is not None
        if valid_group:
            elements = list(group.discrete[1:])
            if group.axis is not None:
                elements.extend(element @ group.spin(np.radians(angle))
                                for element in group.discrete for angle in GENERIC_ANGLES_DEG)
            valid_group = all(self.selfmap.coverage(element) >= self.cfg.autosym_min_coverage for element in elements)
        if not valid_group:
            self.cyclic, self.continuous = previous_cyclic, previous_continuous
            return False
        self.group = group
        return True

    def _build(self):
        """Close the discrete generators and combine them with any continuous symmetry axis."""
        translation_tolerance = self.selfmap.tolerance
        generators = [rotation_about_point(rotvec_to_matrix(symmetry["axis"] * 2. * np.pi / symmetry["order"]),
                                           symmetry["point"]) for symmetry in self.cyclic]
        elements = [np.eye(4)]
        frontier = [np.eye(4)]
        while frontier and len(elements) <= 60:
            next_frontier = []
            for element in frontier:
                for generator in generators:
                    candidate = generator @ element
                    if not any(rotation_angle_deg(candidate, known) < 1.
                               and np.linalg.norm(candidate[:3, 3] - known[:3, 3]) < translation_tolerance
                               for known in elements):
                        elements.append(candidate)
                        next_frontier.append(candidate)
            frontier = next_frontier
        if len(elements) > 60:
            return None
        if self.continuous is None:
            group_order = len(elements)
            label = f"auto:C{self.cyclic[0]['order']}" if len(self.cyclic) == 1 else f"auto:discrete({group_order})"
            return SymmetryGroup(discrete=elements[1:], label=label if group_order > 1 else "none")
        axis = self.continuous["axis"]
        flips = [element for element in elements[1:] if float(axis @ element[:3, :3] @ axis) < -.99]
        return SymmetryGroup(discrete=flips[:1], axis=axis, axis_point=self.continuous["point"],
                             label="auto:axial+flip" if flips else "auto:axial")

    # ---- reporting ---------------------------------------------------------------
    def report(self):
        """Return the learned symmetries, measured tolerance and hypothesis history."""
        return {
            "label": self.group.label,
            "group": self.group.describe(),
            "cyclic": [
                {
                    "axis": symmetry["axis"].tolist(),
                    "point_m": symmetry["point"].tolist(),
                    "order": symmetry["order"],
                    "coverage": symmetry["coverage"],
                }
                for symmetry in self.cyclic
            ],
            "continuous": None
            if self.continuous is None
            else {
                "axis": self.continuous["axis"].tolist(),
                "point_m": self.continuous["point"].tolist(),
                "spin_coverage_min": self.continuous["spin_coverage_min"],
            },
            "hypotheses_examined": len(self.log),
            "hypotheses_rejected": len(self._rejected),
            "tolerance_mm": None if self._map is None else 1000.0 * self._map.tolerance,
            "log": self.log,
        }
