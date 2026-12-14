# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Object symmetries as an explicit, per-object input (numpy only).

A symmetry is a rigid transform S of the original CAD frame (metres) such
that `cam_T_obj @ S` is the same physical configuration. Exact symmetries
must preserve any markings or features that determine the task orientation.

The group is a finite list of discrete transforms, optionally combined with
one continuous axis of revolution.
"""
import numpy as np

from khai_pytorch.ops.models.foundationpose.inference.se3 import (
    make_pose,
    rotation_about_point,
    rotation_angle_deg,
    rotvec_to_matrix,
    skew,
)


def unit_axis(axis):
    """Normalize a finite, nonzero 3D symmetry axis."""
    axis = np.asarray(axis, dtype=np.float64).reshape(3)
    if not np.isfinite(axis).all():
        raise ValueError("Symmetry axis must be finite")
    scale = np.max(np.abs(axis))
    if scale < 1e-12:
        raise ValueError("Symmetry axis has zero length")
    axis = axis / scale
    return axis / np.linalg.norm(axis)


def axis_point_m(point):
    """Validate and copy an object-frame point supplied in metres."""
    point = np.array(point, dtype=np.float64, copy=True).reshape(3)
    if not np.isfinite(point).all():
        raise ValueError("Symmetry axis point must be finite")
    return point


def rigid_transform(value):
    """Validate and copy a homogeneous transform with a proper rotation."""
    transform = np.array(value, dtype=np.float64, copy=True).reshape(4, 4)
    if not np.isfinite(transform).all():
        raise ValueError("Symmetry transform must be finite")
    if not np.allclose(transform[3], [0, 0, 0, 1], atol=1e-9, rtol=0):
        raise ValueError("Symmetry transform is not homogeneous")
    rotation = transform[:3, :3]
    if (not np.allclose(rotation.T @ rotation, np.eye(3), atol=1e-3, rtol=0)
            or abs(np.linalg.det(rotation) - 1.) > 1e-3):
        raise ValueError("Symmetry transform is not a proper rotation")
    return transform


class SymmetryGroup:
    """Represent equivalent object poses using discrete transforms and an optional spin axis."""

    def __init__(self, discrete=None, axis=None, axis_point=None, label="none"):
        """Include the identity and store unique transforms in the original CAD frame."""
        elements = [np.eye(4)]
        for S in (() if discrete is None else discrete):
            S = rigid_transform(S)
            if not any(np.allclose(S, E, atol=1e-7) for E in elements):
                elements.append(S)
        self.discrete = elements
        self.axis = None if axis is None else unit_axis(axis)
        self.axis_point = np.zeros(3) if axis_point is None else axis_point_m(axis_point)
        self.label = label

    # ---- construction -------------------------------------------------------
    @classmethod
    def none(cls):
        """Return the group containing only the identity transform."""
        return cls(label="none")

    @classmethod
    def cyclic(cls, axis, order, point=(0., 0., 0.)):
        """C_n: rotations by k*360/n about `axis` through `point`."""
        axis = unit_axis(axis)
        if int(order) < 2:
            return cls.none()
        mats = [rotation_about_point(rotvec_to_matrix(axis * (2. * np.pi * k / order)), point)
                for k in range(1, int(order))]
        return cls(discrete=mats, label=f"C{int(order)}")

    @classmethod
    def axial(cls, axis, point=(0., 0., 0.), flip_axis=None):
        """Surface of revolution about `axis` through `point`.

        `flip_axis`, if given, adds the half turn about that perpendicular
        axis (an object whose two ends are also indistinguishable).
        """
        discrete = []
        if flip_axis is not None:
            discrete.append(rotation_about_point(rotvec_to_matrix(unit_axis(flip_axis) * np.pi), point))
        return cls(discrete=discrete, axis=axis, axis_point=point, label="axial")

    @classmethod
    def from_rotations(cls, rotations, point):
        """Rotation-only declarations; the translation is fixed so `point` stays put.

        For a true symmetry the surface centroid maps to itself, so passing
        the area-weighted centroid recovers the full rigid transform without
        depending on where the CAD origin was authored.
        """
        mats = [rotation_about_point(np.asarray(R, dtype=np.float64).reshape(3, 3), point)
                for R in rotations]
        return cls(discrete=mats, label="discrete")

    @classmethod
    def from_bop(cls, info, unit_to_m=1e-3, axis_point=None):
        """From a BOP `models_info.json` entry (translations/offsets in `unit_to_m` units)."""
        discrete = []
        for flat in info.get("symmetries_discrete", []) or []:
            S = np.asarray(flat, dtype=np.float64).reshape(4, 4).copy()
            S[:3, 3] *= unit_to_m
            discrete.append(S)
        axis = point = None
        continuous = info.get("symmetries_continuous", []) or []
        if len(continuous) > 1:
            raise ValueError("More than one continuous axis is not supported")
        if continuous:
            axis = continuous[0]["axis"]
            point = np.asarray(continuous[0].get("offset", [0, 0, 0]), dtype=np.float64) * unit_to_m
            if axis_point is not None:
                point = axis_point
        label = "axial" if axis is not None else ("discrete" if discrete else "none")
        return cls(discrete=discrete, axis=axis, axis_point=point, label=label)

    @classmethod
    def from_spec(cls, spec, centroid=None):
        """Parse an explicit symmetry declaration in the authored CAD frame.

        {"type": "none"}
        {"type": "cyclic", "axis": [0,0,1], "order": 2, "point": "centroid" | [x,y,z]}
        {"type": "axial",  "axis": [...], "point": "centroid" | [x,y,z]}
        {"type": "rotations", "rotations": [[3x3], ...], "point": "centroid" | [x,y,z]}
        {"type": "bop", "symmetries_discrete": [...], "symmetries_continuous": [...], "unit_to_m": 0.001}
        """
        if spec is None:
            return cls.none()
        kind = spec.get("type", "none")
        if kind == "none":
            return cls.none()

        def point():
            """Resolve the axis point from explicit coordinates or the surface centroid."""
            p = spec.get("point", "centroid")
            if isinstance(p, str):
                if centroid is None:
                    raise ValueError("Spec asks for the centroid but none was supplied")
                return np.asarray(centroid, dtype=np.float64)
            return np.asarray(p, dtype=np.float64)

        if kind == "cyclic":
            return cls.cyclic(spec["axis"], spec["order"], point())
        if kind == "axial":
            return cls.axial(spec["axis"], point(), spec.get("flip_axis"))
        if kind == "rotations":
            return cls.from_rotations(spec["rotations"], point())
        if kind == "bop":
            return cls.from_bop(spec, spec.get("unit_to_m", 1e-3))
        raise ValueError(f"Unknown symmetry spec type: {kind}")

    # ---- basic queries ---------------------------------------------------------
    @property
    def is_trivial(self):
        """Return whether the identity is the only symmetry."""
        return len(self.discrete) == 1 and self.axis is None

    def spin(self, theta):
        """Rotation by `theta` radians about the continuous axis."""
        if self.axis is None:
            return np.eye(4)
        return rotation_about_point(rotvec_to_matrix(self.axis * theta), self.axis_point)

    def sampled(self, steps=72):
        """Finite sampling of the whole group, shape (K, 4, 4)."""
        out = []
        for D in self.discrete:
            if self.axis is None:
                out.append(D)
            else:
                out.extend(D @ self.spin(2. * np.pi * j / steps) for j in range(steps))
        return np.stack(out)

    def describe(self):
        """Summarize the discrete and axial symmetries in JSON-compatible fields."""
        return {
            "label": self.label,
            "discrete_nonidentity": len(self.discrete) - 1,
            "continuous_axis": None if self.axis is None else self.axis.tolist(),
            "axis_point_m": None if self.axis is None else self.axis_point.tolist(),
        }

    # ---- choosing a representative ---------------------------------------------
    def closest_to(self, pose, reference, spin=True):
        """Member of the orbit of `pose` whose rotation is nearest `reference`.

        With `spin=False` only the discrete elements are considered and the
        rotation about a continuous axis is left as it is.

        Ties in angle (within 1e-6 deg) are broken by origin distance. For a
        continuous axis the optimal spin is closed form: with
        M = R_ref^T R_pose and K = skew(axis),
        trace(M Rot(axis, t)) = A cos t + B sin t + C, maximised at
        t = atan2(B, A) where A = tr(M) - a^T M a and B = tr(M K).
        """
        pose = np.asarray(pose, dtype=np.float64)
        reference = np.asarray(reference, dtype=np.float64)
        best = None
        for k, D in enumerate(self.discrete):
            cand = pose @ D
            angle_spin = 0.
            if self.axis is not None and spin:
                M = reference[:3, :3].T @ cand[:3, :3]
                a = self.axis
                A = np.trace(M) - a @ M @ a
                B = np.trace(M @ skew(a))
                angle_spin = float(np.arctan2(B, A))
                cand = cand @ self.spin(angle_spin)
            angle = rotation_angle_deg(cand, reference)
            dist = float(np.linalg.norm(cand[:3, 3] - reference[:3, 3]))
            key = (round(angle, 6), dist)
            if best is None or key < best[0]:
                best = (key, cand, {"element": k, "spin_deg": float(np.degrees(angle_spin)), "angle_deg": angle})
        return best[1], best[2]

    def canonical(self, pose, canonical_rotation=None):
        """Deterministic representative when there is no previous pose.

        Picks the discrete orbit member whose rotation is closest to
        `canonical_rotation` (camera axes by default). Two independent
        registrations of the same physical pose then report the same member,
        except within a hair of the decision boundary, which is what a
        temporal reference is for. The spin about a continuous axis is left as
        v1 estimated it: real parts are rarely perfect solids of revolution,
        and v1's spin may carry information that a canonical angle would discard.
        """
        R = np.eye(3) if canonical_rotation is None else np.asarray(canonical_rotation, dtype=np.float64)
        return self.closest_to(pose, make_pose(R, np.asarray(pose)[:3, 3]), spin=False)

    def rotation_error_deg(self, pose, reference):
        """Smallest rotation angle between `pose` and any member of the orbit of `reference`."""
        # (pose @ S) vs reference over S  ==  pose vs (reference @ S^-1); the orbit is the same set.
        return self.closest_to(reference, pose)[1]["angle_deg"]

    # ---- symmetry-aware distance ------------------------------------------------
    def invariant_points(self, pts, diameter):
        """Points whose displacement does not depend on an unobservable spin."""
        if self.axis is None:
            return np.asarray(pts, dtype=np.float64)
        half = .5 * float(diameter) * self.axis
        return np.stack([self.axis_point + half, self.axis_point - half])

    def displacement_to(self, poses, pose_b, pts, diameter):
        """Largest model-point displacement between each of `poses` and `pose_b`,
        minimised over the declared symmetries. Shapes: (N,4,4), (4,4) -> (N,).
        """
        poses = np.asarray(poses, dtype=np.float64).reshape(-1, 4, 4)
        pose_b = np.asarray(pose_b, dtype=np.float64)
        x = self.invariant_points(pts, diameter)
        a = np.einsum("nij,pj->npi", poses[:, :3, :3], x) + poses[:, None, :3, 3]
        best = np.full(len(poses), np.inf)
        for D in self.discrete:
            T = pose_b @ D
            b = x @ T[:3, :3].T + T[:3, 3]
            best = np.minimum(best, np.linalg.norm(a - b[None], axis=2).max(axis=1))
        return best

    def displacement(self, pose_a, pose_b, pts, diameter):
        """Return the symmetry-aware maximum point displacement between two poses."""
        return float(self.displacement_to(np.asarray(pose_a)[None], pose_b, pts, diameter)[0])
