# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Symmetry card: what a CAD's own geometry says about turning it onto itself (numpy + scipy only).

Built once per CAD, before any frame, from vertices and triangles alone:

    card = build_card(vertices, faces)          # metres; a few seconds on one CPU thread
    card.save("my_part.symmetry.json")
    fixed = FixedFoundationPose(est, symmetry=card)

The card sorts every rotation that maps the part (nearly) onto itself into two kinds.

**Exact** symmetries: at least `autosym_min_coverage` of the surface lands on the surface
within tolerance. The two poses are the same physical configuration; the wrapper treats them
as one (one candidate mode, one reported member, as for a declared symmetry).

**Near** symmetries: most of the surface lands on the surface (`card_near_min_coverage`), but
a region does not (a key, a notch, an unequal handle). The two poses are *different*
configurations that an estimator can confuse. They are never merged. The wrapper keeps the
side of the running track and changes side only when a side judge says so repeatedly
(see FixedFoundationPose._resolve_side).

How the search works. A symmetry of a body keeps its surface centroid in place, so the
candidates are rotations about the centroid: turns of 360/n about axes spread over the
hemisphere. A coarse score ranks them; the best are registered onto the CAD itself
(point-to-plane ICP), which removes the grid error, and are then measured on the full
surface sample. About each confirmed axis the turn orders 2..`card_max_order` and a
continuous revolution are tested, and the group is closed and re-verified element by
element (see autosym). Nothing depends on where the CAD origin or axes were authored.

Colour. Geometry is not all v1 sees. When the CAD carries a texture or vertex colours, an
exact symmetry of the shape is kept as exact only if the colour survives it as well;
otherwise the two poses are kept apart like the sides of a near symmetry (reason "colour").
An uncoloured CAD is judged on shape alone.

Limits, by construction: mirror symmetries are ignored (a mirror image is not a pose);
turn orders that are a prime above 13 are not proposed; a ball is reported as one axis of
revolution. Geometry cannot know what the task distinguishes (a printed label or a marked corner):
that is what `policy` is for, see `SymmetryCard.set_policy`.
"""
import dataclasses
import json
import tempfile
import time
from pathlib import Path

import numpy as np
from scipy.spatial import cKDTree

from khai_pytorch.ops.models.foundationpose.inference.autosym import (
    GENERIC_ANGLES_DEG,
    SymmetryLearner,
    _parallel,
)
from khai_pytorch.ops.models.foundationpose.inference.config import FixConfig
from khai_pytorch.ops.models.foundationpose.inference.se3 import (
    inverse,
    matrix_to_rotvec,
    rotation_about_point,
    rotation_angle_deg,
    rotvec_to_matrix,
)
from khai_pytorch.ops.models.foundationpose.inference.symmetry import (
    SymmetryGroup,
    axis_point_m,
    rigid_transform,
    unit_axis,
)
from khai_pytorch.ops.models.foundationpose.utils.mesh import mesh_diameter

CARD_VERSION = 1


def hemisphere(n):
    """`n` unit vectors spread evenly over the upper hemisphere (Fibonacci lattice)."""
    k = np.arange(int(n)) + .5
    z = k / int(n)
    phi = np.pi * (1. + 5. ** .5) * k
    r = np.sqrt(1. - z * z)
    return np.stack([r * np.cos(phi), r * np.sin(phi), z], axis=1)


def color_samples(vertices, faces, n=20000, vertex_colors=None, uv=None, image=None, seed=3):
    """Surface points with their colour (0..1 RGB), for the appearance check of a card.

    Give either `vertex_colors` (N,3 or N,4; 0..255 or 0..1) or per-vertex `uv` (N,2) with
    a texture `image` (H,W,3+). Per-face UVs (F,3,2) preserve seams. Returns (points, rgb), or None when there is no colour.
    """
    v = np.asarray(vertices, dtype=np.float64)
    f = np.asarray(faces, dtype=np.int64)
    a, b, c = v[f[:, 0]], v[f[:, 1]], v[f[:, 2]]
    area2 = np.linalg.norm(np.cross(b - a, c - a), axis=1)
    ok = area2 > 1e-18
    if not ok.any():
        return None
    rng = np.random.RandomState(seed)
    idx = rng.choice(np.flatnonzero(ok), size=int(n), p=area2[ok] / area2[ok].sum())
    u, w = rng.rand(int(n)), rng.rand(int(n))
    flip = u + w > 1.
    u[flip], w[flip] = 1. - u[flip], 1. - w[flip]
    bary = np.stack([1. - u - w, u, w], axis=1)
    pts = np.einsum("nk,nkj->nj", bary, v[f[idx]])
    if uv is not None and image is not None:
        img = np.asarray(image)[..., :3].astype(np.float64)
        if img.max() > 1.5:
            img = img / 255.
        coords = np.asarray(uv, dtype=np.float64)
        tri_uv = coords[idx] if coords.ndim == 3 else coords[f[idx]]
        st = np.einsum("nk,nkj->nj", bary, tri_uv)
        col = np.clip(np.round(st[:, 0] % 1. * (img.shape[1] - 1)).astype(int), 0, img.shape[1] - 1)
        row = np.clip(np.round((1. - st[:, 1] % 1.) * (img.shape[0] - 1)).astype(int), 0, img.shape[0] - 1)
        return pts, img[row, col]
    if vertex_colors is not None:
        vc = np.asarray(vertex_colors, dtype=np.float64)[:, :3]
        if vc.max() > 1.5:
            vc = vc / 255.
        return pts, np.einsum("nk,nkj->nj", bary, vc[f[idx]])
    return None


def mesh_colours(mesh, vertices):
    """Sample KHAI vertex colours or a BOP texture with per-face UV coordinates."""
    faces = np.asarray(mesh["faces"])
    if "texture" in mesh:
        return color_samples(vertices, faces, uv=np.asarray(mesh["face_uv"]), image=np.asarray(mesh["texture"]))
    if "colors" in mesh:
        colors = np.asarray(mesh["colors"])
        if np.ptp(colors, axis=0).max() > 8 / 255:
            return color_samples(vertices, faces, vertex_colors=colors)
    return None


class _Appearance:
    """Does the surface colour survive a symmetry? Colour differences between each sample and
    the sample it lands on, against the same statistic for a sample and its nearest neighbour
    (the texture's own fine detail)."""

    def __init__(self, points, rgb, bound):
        """Index coloured surface samples and measure the colour variation between nearest neighbours."""
        self.points = np.asarray(points, dtype=np.float64)
        self.rgb = np.asarray(rgb, dtype=np.float64)
        self.tree = cKDTree(self.points)
        self.bound = float(bound)
        j = self.tree.query(self.points, k=2)[1][:, 1]
        self.baseline = self._stats(np.linalg.norm(self.rgb - self.rgb[j], axis=1), 1.)
        self.contrast = float(np.linalg.norm(self.rgb - self.rgb.mean(axis=0), axis=1).mean())

    @staticmethod
    def _stats(delta, matched):
        """Report the matched fraction, mean RGB distance and fractions above the two colour thresholds."""
        if not len(delta):
            return {"matched": float(matched), "mean": None, "share_015": None, "share_030": None}
        return {
            "matched": float(matched),
            "mean": float(delta.mean()),
            "share_015": float((delta > 0.15).mean()),
            "share_030": float((delta > 0.30).mean()),
        }

    def compare(self, S):
        """Measure colour differences between matched samples after applying a symmetry."""
        S = np.asarray(S, dtype=np.float64)
        d, j = self.tree.query(self.points @ S[:3, :3].T + S[:3, 3], distance_upper_bound=self.bound)
        ok = np.isfinite(d)
        return self._stats(np.linalg.norm(self.rgb[ok] - self.rgb[j[ok]], axis=1), ok.mean())


def _propose(smap, cfg):
    """Turns of 360/n about a grid of axes through the centroid, ranked by a coarse score:
    the mean distance (truncated) from a few moved surface points to the surface, as a
    fraction of the diameter, read from the distance field. Only the best axis of each
    neighbourhood is kept."""
    axes = hemisphere(cfg.card_axes)
    x = smap.query[:cfg.card_coarse_points] - smap.centroid
    cap = cfg.card_coarse_cap_frac * smap.diameter
    # Neighbours on the sphere, an axis and its opposite being the same line.
    both = np.vstack([axes, -axes])
    hits = cKDTree(both).query_ball_point(axes, 2. * np.sin(np.radians(cfg.card_neighbour_deg) / 2.))
    width = max(len(h) for h in hits)
    nb = np.full((len(axes), width), len(axes), dtype=np.int64)
    for i, h in enumerate(hits):
        nb[i, :len(h)] = np.asarray(h) % len(axes)
    out = []
    for n in cfg.card_proposal_orders:
        th = 2. * np.pi / n
        score = np.empty(len(axes))
        for lo in range(0, len(axes), 500):      # in blocks, to bound memory
            a = axes[lo:lo + 500]
            moved = (np.cos(th) * x[None] + np.sin(th) * np.cross(a[:, None, :], x[None])
                     + (1. - np.cos(th)) * (a @ x.T)[:, :, None] * a[:, None, :])
            d = smap.field_distance(moved + smap.centroid)
            score[lo:lo + 500] = np.minimum(d, cap).reshape(len(a), -1).mean(axis=1) / smap.diameter
        best_nearby = np.append(score, np.inf)[nb].min(axis=1)
        for i in np.flatnonzero(score <= best_nearby + 1e-12):
            out.append({"order": int(n), "axis": axes[i], "score": float(score[i])})
    return sorted(out, key=lambda r: r["score"])


def _axis_of(S, centroid, smap):
    """Unit axis and a point on it for a rigid transform that is (nearly) a pure rotation."""
    rv = matrix_to_rotvec(S[:3, :3])
    theta = float(np.linalg.norm(rv))
    axis = rv / max(theta, 1e-12)
    point = np.asarray(centroid, dtype=np.float64)
    if np.degrees(theta) >= 30.:
        A = np.eye(3) - S[:3, :3]
        fixed = np.linalg.solve(A.T @ A + 1e-9 * np.eye(3), A.T @ S[:3, 3] + 1e-9 * point)
        if smap.coverage(rotation_about_point(S[:3, :3], fixed)) > smap.coverage(rotation_about_point(S[:3, :3], point)):
            point = fixed
    return axis, point


class SymmetryCard:
    """Exact and near symmetries of one CAD, in its own frame (metres)."""

    def __init__(self, exact=None, near=None, near_axes=None, meta=None):
        """Store the exact group and normalize near-symmetry turns, axes and their policies."""
        self.exact = exact or SymmetryGroup.none()
        self.near = []
        for n in near or []:
            n = dict(n)
            n["transform"] = rigid_transform(n["transform"])
            if "angle_deg" not in n:
                n["angle_deg"] = rotation_angle_deg(n["transform"], np.eye(3))
            n.setdefault("policy", "keep_side")
            self.near.append(n)
        self.near_axes = []
        for a in near_axes or []:
            a = dict(a)
            a["axis"] = unit_axis(a["axis"])
            a["point_m"] = axis_point_m(a["point_m"])
            a.setdefault("policy", "keep_side")
            self.near_axes.append(a)
        self.meta = dict(meta or {})
        self.learner = None        # set by build_card; not saved

    # ---- construction ---------------------------------------------------------------
    @classmethod
    def declare(cls, exact=None, near=None, near_axes=None, name=None):
        """A hand-written card. `near`: 4x4 transforms of the CAD frame; `near_axes`:
        (axis, point) pairs about which any spin is a near symmetry."""
        return cls(exact, [{"transform": T} for T in (() if near is None else near)],
                   [{"axis": a, "point_m": p} for a, p in near_axes or []], {"name": name, "declared": True})

    @classmethod
    def from_dict(cls, d):
        """Reconstruct a card from its versioned dictionary representation."""
        if d.get("version") != CARD_VERSION:
            raise ValueError(f"Unsupported symmetry card version: {d.get('version')}")
        e = d["exact"]
        cont = e.get("continuous")
        exact = SymmetryGroup(discrete=[np.asarray(S, dtype=np.float64) for S in e.get("discrete", [])],
                              axis=None if cont is None else cont["axis"],
                              axis_point=None if cont is None else cont["point_m"], label=e.get("label", "none"))
        return cls(exact, d.get("near", []), d.get("near_axes", []), d.get("meta", {}))

    @classmethod
    def load(cls, path):
        """Read a symmetry card from its JSON file."""
        return cls.from_dict(json.loads(Path(path).read_text()))

    def to_dict(self):
        """Return a JSON-serializable mapping of the exact group, near symmetries and metadata."""
        def plain(x):
            """Convert nested NumPy arrays and scalars to native Python values."""
            if isinstance(x, dict):
                return {k: plain(v) for k, v in x.items()}
            if isinstance(x, (list, tuple)):
                return [plain(v) for v in x]
            if isinstance(x, np.ndarray):
                return x.tolist()
            if isinstance(x, (np.floating, np.integer, np.bool_)):
                return x.item()
            return x
        g = self.exact
        return plain(
            {
                "version": CARD_VERSION,
                "meta": self.meta,
                "exact": {
                    "label": g.label,
                    "discrete": [S for S in g.discrete[1:]],
                    "continuous": None if g.axis is None else {"axis": g.axis, "point_m": g.axis_point},
                },
                "near": self.near,
                "near_axes": self.near_axes,
            }
        )

    def save(self, path):
        """Write the card to a temporary JSON file and atomically replace the destination."""
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        with tempfile.NamedTemporaryFile(mode="w", encoding="utf-8", dir=path.parent, delete=False) as stream:
            tmp = Path(stream.name)
            try:
                json.dump(self.to_dict(), stream, indent=1)
                stream.write("\n")
                stream.close()
                tmp.replace(path)
            finally:
                tmp.unlink(missing_ok=True)

    # ---- what the card says ------------------------------------------------------------
    def _active(self, items):
        """Return indexed near-symmetry entries whose policy is keep_side."""
        return [(i, n) for i, n in enumerate(items) if n.get("policy", "keep_side") == "keep_side"]

    @property
    def has_near(self):
        """Return whether any near turn or axis has an active keep_side policy."""
        return bool(self._active(self.near) or self._active(self.near_axes))

    @property
    def symmetry_class(self):
        """Classify the mesh by its nontrivial exact symmetries and active near symmetries."""
        exact, near = not self.exact.is_trivial, self.has_near
        return "exact+near" if exact and near else "exact" if exact else "near" if near else "none"

    def axes(self):
        """The answer to "symmetric about which axes?": one entry per axis, in the CAD frame.

        Exact axes come from the closed group (a turn of order n about an axis is n - 1 of
        its elements); near axes from the near turns. `order` is None for a revolution.
        """
        centroid = np.asarray(self.meta.get("centroid_m", [0., 0., 0.]), dtype=np.float64)
        out = []

        def add(kind, axis, point, order, **more):
            """Count another turn about an existing discrete axis or record a new axis."""
            for row in out:
                if row["kind"] == kind and row["order"] is not None and order is not None and _parallel(row["axis"], axis, 2.):
                    row["order"] += 1
                    return
            out.append(dict(kind=kind, axis=np.asarray(axis, dtype=np.float64), point_m=np.asarray(point), order=order,
                            **more))

        g = self.exact
        if g.axis is not None:
            out.append(
                {
                    "kind": "exact",
                    "axis": g.axis,
                    "point_m": g.axis_point,
                    "order": None,
                    "also_end_over_end": len(g.discrete) > 1,
                }
            )
        else:
            for S in g.discrete[1:]:
                rv = matrix_to_rotvec(S[:3, :3])
                add("exact", rv / max(np.linalg.norm(rv), 1e-12), centroid, 2)
        for _, a in self._active(self.near_axes):
            out.append(
                {
                    "kind": "near",
                    "axis": a["axis"],
                    "point_m": a["point_m"],
                    "order": None,
                    "reason": a.get("reason", "shape"),
                    "coverage": a.get("spin_coverage_min"),
                }
            )
        for _, n in self._active(self.near):
            axis = n.get("axis")
            if axis is None:
                rv = matrix_to_rotvec(n["transform"][:3, :3])
                axis = rv / max(np.linalg.norm(rv), 1e-12)
            if any(r["kind"] == "near" and r["order"] is not None and _parallel(r["axis"], axis, 2.)
                   and abs(r["turn_deg"] - n.get("angle_deg", 0.)) < 2. for r in out):
                continue  # the inverse of a turn already listed
            out.append(
                {
                    "kind": "near",
                    "axis": np.asarray(axis, dtype=np.float64),
                    "point_m": np.asarray(n.get("point_m", centroid)),
                    "order": 0,
                    "turn_deg": float(n.get("angle_deg", 0.0)),
                    "reason": n.get("reason", "shape"),
                    "coverage": n.get("coverage"),
                    "max_mm": n.get("max_mm"),
                }
            )
        return out

    def describe(self):
        """Summarize the exact group and the geometry and appearance evidence for active near symmetries."""
        return {
            "symmetry_class": self.symmetry_class,
            "exact": self.exact.label.replace("auto:", ""),
            "exact_elements": len(self.exact.discrete) - 1,
            "exact_axis_of_revolution": self.exact.axis is not None,
            "near_turns_deg": [round(float(n.get("angle_deg", 0.0)), 1) for _, n in self._active(self.near)],
            "near_coverage": [n.get("coverage") for _, n in self._active(self.near)],
            "near_reason": [n.get("reason", "shape") for _, n in self._active(self.near)],
            "near_axes_of_revolution": len(self._active(self.near_axes)),
            "near_axes_reason": [a.get("reason", "shape") for _, a in self._active(self.near_axes)],
            "near_colour_differs": [bool(n.get("colour_differs", False)) for _, n in self._active(self.near)]
            + [bool(a.get("colour_differs", False)) for _, a in self._active(self.near_axes)],
            "exact_axis_orders": sorted(
                (a["order"] for a in self.axes() if a["kind"] == "exact" and a["order"] is not None), reverse=True
            ),
        }

    def set_policy(self, policy, near=None, near_axis=None):
        """What the task makes of a near symmetry: "keep_side" (default: the two sides are
        different and the track must not swap them) or "ignore" (do nothing special)."""
        if policy not in ("keep_side", "ignore"):
            raise ValueError(f"Unknown policy: {policy}")
        for items, idx in ((self.near, near), (self.near_axes, near_axis)):
            for i in ([] if idx is None else [idx] if np.isscalar(idx) else idx):
                items[i]["policy"] = policy

    def demote_exact(self):
        """Treat the exact symmetries as near ones: for a task that does tell the equivalent
        poses apart by something geometry cannot see (a printed label, well A1). The wrapper
        then keeps whichever member the track started on instead of reporting a canonical one."""
        g = self.exact
        near = [{"transform": S, "angle_deg": rotation_angle_deg(S, np.eye(3)), "coverage": 1., "reason": "task"}
                for S in g.discrete[1:]]
        axes = [] if g.axis is None else [{"axis": g.axis, "point_m": g.axis_point, "reason": "task"}]
        return SymmetryCard(SymmetryGroup.none(), near + self.near, axes + self.near_axes, dict(self.meta, demoted=True))

    def matches(self, diameter, centroid, rel=0.02):
        """Is this the card of a mesh with that diameter and surface centroid (metres)?"""
        d, c = self.meta.get("diameter_m"), self.meta.get("centroid_m")
        if d is None or c is None:
            return True
        return bool(abs(d - diameter) <= rel * d and np.linalg.norm(np.asarray(c) - centroid) <= rel * d)

    # ---- queries used while estimating ----------------------------------------------------
    def counterparts(self, pose):
        """The other sides of `pose` under the discrete near turns: [(index, cam_T_obj), ...]."""
        pose = np.asarray(pose, dtype=np.float64)
        return [(i, pose @ n["transform"]) for i, n in self._active(self.near)]

    def relation(self, pose_ref, pose_other, min_turn_deg, max_residual_deg):
        """Is `pose_other` a near-symmetric counterpart of `pose_ref` (both cam_T_obj, same frame)?

        Returns None, or a dict with `element` (CAD-frame transform E such that
        pose_other ~ pose_ref @ E, exact symmetries included), `residual_deg` (how far
        pose_other is from pose_ref @ E), `kind` and `index`.
        """
        pose_ref = np.asarray(pose_ref, dtype=np.float64)
        pose_other = np.asarray(pose_other, dtype=np.float64)
        best = None
        for i, n in self._active(self.near):
            for G in self.exact.discrete:      # the reference itself may be reported as any exact member
                member, info = self.exact.closest_to(pose_ref @ G @ n["transform"], pose_other)
                if best is None or info["angle_deg"] < best["residual_deg"]:
                    best = {
                        "kind": "turn",
                        "index": i,
                        "element": inverse(pose_ref) @ member,
                        "residual_deg": info["angle_deg"],
                    }
        if self.exact.axis is None:
            for j, a in self._active(self.near_axes):
                group = SymmetryGroup(discrete=self.exact.discrete[1:], axis=a["axis"], axis_point=a["point_m"])
                member, info = group.closest_to(pose_ref, pose_other)
                E = inverse(pose_ref) @ member
                if self.exact.rotation_error_deg(pose_ref @ E, pose_ref) < min_turn_deg:
                    continue      # an ordinary small difference, not another side
                if best is None or info["angle_deg"] < best["residual_deg"]:
                    best = {"kind": "spin", "index": j, "element": E, "residual_deg": info["angle_deg"]}
        if best is None or best["residual_deg"] > max_residual_deg:
            return None
        best["turn_deg"] = rotation_angle_deg(best["element"], np.eye(3))
        item = (self.near if best["kind"] == "turn" else self.near_axes)[best["index"]]
        best["reason"] = item.get("reason", "shape")
        best["colour_differs"] = bool(item.get("colour_differs", False))
        return best

    def side_of(self, pose, reference, max_residual_deg=45.):
        """Which side of `reference` is `pose` on? 0: the same side; i + 1: the side of near
        turn i; -1: neither (further than `max_residual_deg` from every side). Spins about a
        near axis of revolution are not sides and are not considered here."""
        best = (self.exact.rotation_error_deg(pose, reference), 0)
        for i, n in self._active(self.near):
            for G in self.exact.discrete:
                err = self.exact.rotation_error_deg(pose, np.asarray(reference) @ G @ n["transform"])
                if err < best[0]:
                    best = (err, i + 1)
        return (best[1] if best[0] <= max_residual_deg else -1), float(best[0])


def build_card(vertices, faces, diameter=None, cfg=None, name=None, appearance=None):
    """Examine a CAD (metres) and return its SymmetryCard. See the module docstring.

    `appearance`: optional (points, rgb) from `color_samples`; when given, the card also
    records whether the surface colour survives each symmetry."""
    cfg = cfg or FixConfig()
    t0 = time.time()
    v = np.asarray(vertices, dtype=np.float64)
    f = np.asarray(faces, dtype=np.int64)
    D = float(diameter) if diameter else mesh_diameter(v)
    learner = SymmetryLearner(v, f, D, dataclasses.replace(
        cfg, autosym_orders=tuple(range(2, cfg.card_max_order + 1))))
    smap = learner.selfmap
    c = smap.centroid
    eye = np.eye(4)
    seen, examined, near_raw = [], [], []
    best_refused = 0.
    gate = cfg.card_gate_frac * D
    proposals = _propose(smap, cfg)
    for p in proposals:
        if len(examined) >= cfg.card_max_examined:
            break
        S0 = rotation_about_point(rotvec_to_matrix(p["axis"] * 2. * np.pi / p["order"]), c)
        if learner.residual_deg(S0) < cfg.card_same_deg or any(
                rotation_angle_deg(S0, T) < cfg.card_same_deg for T in seen):
            continue
        row = {"order": p["order"], "coarse_score": p["score"]}
        examined.append(row)
        seen.append(S0)
        # Cheap look first: a hypothesis that leaves much of the surface far away is not worth registering.
        far = smap.field_distance(smap.query[:1000] @ S0[:3, :3].T + S0[:3, 3]) > gate
        if far.mean() > .4:
            row["result"] = "far"
            continue
        S = smap.refine(S0, iterations=20, n_points=2000, gate_frac=cfg.card_gate_frac)
        if S is None:
            row["result"] = "no_overlap"
            continue
        angle = rotation_angle_deg(S, eye)
        if angle < max(5., 180. / p["order"]):
            row["result"] = "fell_back_to_identity"
            continue
        if any(rotation_angle_deg(S, T) < cfg.card_same_deg for T in seen[:-1]):
            row["result"] = "duplicate"
            continue
        seen.append(S)
        coverage = smap.coverage(S)
        row.update(angle_deg=angle, coverage=coverage)
        if coverage >= cfg.autosym_min_coverage:
            rec = learner.test_transform(S, "card")
            row["result"] = "exact:" + rec["verdict"]
            if rec["verdict"] in ("learned", "known", "learned_other", "below_threshold"):
                continue
        if coverage >= cfg.card_near_min_coverage:
            axis, point = _axis_of(S, c, smap)
            near_raw.append(dict(transform=S, angle_deg=angle, axis=axis, point_m=point, **smap.deviation(S)))
            row["result"] = (row["result"] + "|near") if "result" in row else "near"
        else:
            row["result"] = "refused"
            best_refused = max(best_refused, coverage)

    exact = learner.group
    # Near turns: not already explained by an exact symmetry, one per side.
    near_raw = [n for n in near_raw if learner.residual_deg(n["transform"]) >= cfg.autosym_min_angle_deg]
    near_raw.sort(key=lambda n: -n["coverage"])
    # A near axis of revolution: every spin about the axis of a near turn is itself a near symmetry.
    near_axes = []
    for n in near_raw:
        if exact.axis is not None or any(_parallel(n["axis"], a["axis"], 5.) for a in near_axes):
            continue
        devs = [smap.deviation(rotation_about_point(rotvec_to_matrix(n["axis"] * np.radians(a)), n["point_m"]))
                for a in GENERIC_ANGLES_DEG]
        if min(d["coverage"] for d in devs) >= cfg.card_near_min_coverage:
            near_axes.append(
                {
                    "axis": n["axis"],
                    "point_m": n["point_m"],
                    "spin_coverage_min": min(d["coverage"] for d in devs),
                    "p99_mm": max(d["p99_mm"] for d in devs),
                    "max_mm": max(d["max_mm"] for d in devs),
                    "policy": "keep_side",
                }
            )
    near = []
    for n in near_raw:
        if any(_parallel(n["axis"], a["axis"], 5.) for a in near_axes):
            continue      # a spin about a near axis of revolution
        if any(exact.rotation_error_deg(n["transform"], m["transform"]) < 2. * cfg.card_same_deg for m in near):
            continue
        n = dict(n, differs_share=1. - n["coverage"], policy="keep_side")
        near.append(n)
        inv = inverse(n["transform"])
        if all(exact.rotation_error_deg(inv, m["transform"]) >= 2. * cfg.card_same_deg for m in near):
            near.append(dict(n, transform=inv, axis=-n["axis"], inverse_of=len(near) - 1))
        if len(near) >= cfg.card_max_near:
            break
    report = learner.report()
    meta = {
        "name": name,
        "diameter_m": D,
        "centroid_m": c.tolist(),
        "surface_area_m2": smap.area,
        "tolerance_mm": 1000.0 * smap.tolerance,
        "exact_min_coverage": cfg.autosym_min_coverage,
        "near_min_coverage": cfg.card_near_min_coverage,
        "vertices": len(v),
        "triangles": len(f),
        "exact_axes": report["cyclic"],
        "exact_revolution": report["continuous"],
        "proposals": len(proposals),
        "examined": examined,
        "best_refused_coverage": best_refused,
        "seconds": time.time() - t0,
    }
    for n in near:
        n["reason"] = "shape"
    for a in near_axes:
        a["reason"] = "shape"
    look = None if appearance is None else _Appearance(appearance[0], appearance[1], max(2. * smap.tolerance, .02 * D))

    def excess(stats):
        """Measure the fraction of large RGB differences above the mesh's nearest-neighbour baseline."""
        return -1. if stats["share_030"] is None else stats["share_030"] - look.baseline["share_030"]

    if look is not None:
        # Does the colour differ between the two sides of each near symmetry? Where it does,
        # v1's scorer (which sees RGB) can be asked which side the image shows.
        for n in near:
            n["colour_excess"] = excess(look.compare(n["transform"]))
            n["colour_differs"] = bool(n["colour_excess"] >= cfg.card_colour_share)
        for a in near_axes:
            a["colour_excess"] = max(excess(look.compare(rotation_about_point(
                rotvec_to_matrix(a["axis"] * np.radians(g)), a["point_m"]))) for g in GENERIC_ANGLES_DEG)
            a["colour_differs"] = bool(a["colour_excess"] >= cfg.card_colour_share)
        meta["appearance"] = {
            "samples": len(look.points),
            "baseline": look.baseline,
            "contrast": look.contrast,
            "turns": [],
            "revolution": None,
            "kept_turns": 0,
            "kept_revolution": False,
        }
    if look is not None and not exact.is_trivial:
        # Colour: an exact symmetry of the shape that changes the look of the part is not one for v1.
        turns = [(S, look.compare(S)) for S in exact.discrete[1:]]
        spins = None if exact.axis is None else max(
            (look.compare(exact.spin(np.radians(a))) for a in GENERIC_ANGLES_DEG), key=excess)
        keep = [S for S, st in turns if excess(st) < cfg.card_colour_share]
        keep_axis = spins is not None and excess(spins) < cfg.card_colour_share
        meta["appearance"].update(
            turns=[dict(st, angle_deg=rotation_angle_deg(S, eye), excess=excess(st)) for S, st in turns],
            revolution=None if spins is None else dict(spins, excess=excess(spins)),
            kept_turns=len(keep), kept_revolution=bool(keep_axis))
        if len(keep) < len(turns) or (spins is not None and not keep_axis):
            # What survives must still be a group; if it is not, nothing is treated as exact.
            closed = all(any(rotation_angle_deg(A @ B, C) < 1. for C in [eye] + keep) for A in keep for B in keep)
            if not closed:
                keep, keep_axis = [], False
            lost = [S for S, _ in turns if not any(S is K for K in keep)]
            by_id = {id(S): excess(st) for S, st in turns}
            coloured = [
                {
                    "transform": S,
                    "angle_deg": rotation_angle_deg(S, eye),
                    "axis": _axis_of(S, c, smap)[0],
                    "point_m": c,
                    "coverage": smap.coverage(S),
                    "differs_share": 0.0,
                    "policy": "keep_side",
                    "reason": "colour",
                    "colour_excess": by_id[id(S)],
                    "colour_differs": True,
                }
                for S in lost
            ]
            coloured_axes = []
            if spins is not None and not keep_axis:
                coloured_axes = [
                    {
                        "axis": exact.axis,
                        "point_m": exact.axis_point,
                        "spin_coverage_min": 1.0,
                        "policy": "keep_side",
                        "reason": "colour",
                        "colour_excess": excess(spins),
                        "colour_differs": True,
                    }
                ]
                # with the spin no longer free, turns about that axis are sides of their own only through it
                coloured = [n for n in coloured if not _parallel(n["axis"], exact.axis, 5.)]
            label = ("none" if not keep and not keep_axis else "auto:axial" + ("+flip" if keep else "") if keep_axis
                     else "auto:C2" if len(keep) == 1 else f"auto:discrete({len(keep) + 1})")
            exact = SymmetryGroup(discrete=keep, axis=exact.axis if keep_axis else None,
                                  axis_point=exact.axis_point if keep_axis else None, label=label)
            near = (coloured + near)[:cfg.card_max_near]
            near_axes = coloured_axes + near_axes
    meta["seconds"] = time.time() - t0
    card = SymmetryCard(exact, near, near_axes, meta)
    card.learner = learner
    return card
