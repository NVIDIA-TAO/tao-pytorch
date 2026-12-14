# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Select and refine native FoundationPose candidates using measured depth and CAD symmetry."""
import hashlib
import time
from pathlib import Path

import numpy as np
import torch
from scipy import ndimage

from khai_pytorch.ops.models.foundationpose.inference.autosym import (
    SymmetryLearner,
    surface_centroid,
)
from khai_pytorch.ops.models.foundationpose.inference.config import FixConfig
from khai_pytorch.ops.models.foundationpose.inference.geometry import (
    crop_to_roi,
    depth_noise,
    evidence,
    focused_evidence,
    refine,
    roi_from_mask,
    roi_from_points,
)
from khai_pytorch.ops.models.foundationpose.inference.modes import (
    cluster_modes,
    sample_points,
    select_mode,
)
from khai_pytorch.ops.models.foundationpose.inference.result import PoseResult
from khai_pytorch.ops.models.foundationpose.inference.se3 import (
    inverse,
    rotation_angle_deg,
)
from khai_pytorch.ops.models.foundationpose.inference.symcard import (
    SymmetryCard,
    build_card,
    mesh_colours,
)
from khai_pytorch.ops.models.foundationpose.inference.symmetry import SymmetryGroup


class _Frame:
    """One image as the measured-geometry steps need it: crops on the runtime device and tolerances."""

    def __init__(self, K, H, W, roi, z, m, m_icp, noise=None, tau=None, sigma_d=None):
        """Store camera intrinsics, crop bounds, depth, masks and sensor tolerances for one frame."""
        self.K, self.H, self.W, self.roi = K, H, W, roi
        self.z, self.m, self.m_icp = z, m, m_icp
        self.noise, self.tau, self.sigma_d = noise, tau, sigma_d
        self.rgb = self.depth = None      # full images, for v1's own scorer


def _erode(mask, px):
    """Shrink the mask by px pixels with a square kernel and a foreground image border."""
    if px <= 0:
        return mask
    return ndimage.binary_erosion(mask, structure=np.ones((2 * px + 1, 2 * px + 1), bool), border_value=1)


def _numpy(value, dtype=None):
    """Convert an array or a device tensor to a CPU NumPy array."""
    if hasattr(value, "detach"):
        value = value.detach().cpu().numpy()
    return np.asarray(value, dtype=dtype)


class FixedFoundationPose:
    """Refine and track CAD-to-camera poses with depth evidence and object symmetry."""

    def __init__(self, est, symmetry=None, config=None, canonical_rotation=None, card_dir=None, *, renderer=None):
        """Bind a native runtime. All public poses use the authored CAD frame and metres.

        The runtime supplies its centered mesh, ranked bank, registration, tracking,
        and ordered scores for supplied poses. The ROI renderer returns metric Z,
        camera XYZ, and camera normals on integer sensor rays. By default the native
        runtime renders them. A renderer with the same render method can be injected.
        """
        self.est = est
        self.device = est.device
        self.renderer = est if renderer is None else renderer
        self.cfg = (
            config if isinstance(config, FixConfig) else FixConfig.from_mapping({} if config is None else config)
        )
        self._declared = symmetry
        self.learner = None
        self.card = None
        self.card_dir = card_dir
        self._cards = {}
        self.canonical_rotation = None if canonical_rotation is None else _numpy(canonical_rotation, np.float64)
        self.rebind()

    @property
    def sym(self):
        """The symmetry in force: declared, or whatever has been learned so far in "auto" mode."""
        return self.learner.group if self.learner is not None else self._sym

    # ---- object binding ---------------------------------------------------------
    def rebind(self, symmetry=None):
        """Bind the current backend mesh and clear its prior track and online symmetry estimates."""
        if symmetry is not None:
            self._declared = symmetry
        mesh = self.est.mesh
        self.diameter = float(mesh["diameter"])
        centered_vertices = _numpy(mesh["vertices"], np.float64)
        center = _numpy(mesh["center"], np.float64).reshape(3)
        self.vertices = centered_vertices + center
        self.faces = _numpy(mesh["faces"], np.int64)
        previous, self.learner, self.card = self.learner, None, None
        if isinstance(self._declared, str):
            if self._declared == "auto":
                self.learner = SymmetryLearner(self.vertices, self.faces,
                                               self.diameter, self.cfg)
                self.learner.share_geometry(previous)
                self._sym = SymmetryGroup.none()
            elif self._declared == "cad":
                self.card = self._card_for_mesh()
            else:
                raise ValueError(f"Unknown symmetry mode: {self._declared!r}")
        elif isinstance(self._declared, SymmetryCard):
            self.card = self._declared
            centroid = surface_centroid(self.vertices, self.faces)[0]
            if not self.card.matches(self.diameter, centroid):
                raise ValueError("The symmetry card was built for a different mesh (diameter or centroid differ); "
                                 "check the units and the model file")
        else:
            self._sym = self._declared or SymmetryGroup.none()
        if self.card is not None:
            self._sym = self.card.exact
        self._votes = {}
        self.centered_from_original = np.eye(4)
        self.centered_from_original[:3, 3] = -center
        self.original_from_centered = inverse(self.centered_from_original)
        self.pts = sample_points(self.vertices, self.cfg.n_sample_points)
        self.pts_centered = self.pts - center
        lo, hi = centered_vertices.min(0), centered_vertices.max(0)
        self.corners_centered = np.array([[x, y, z] for x in (lo[0], hi[0]) for y in (lo[1], hi[1])
                                          for z in (lo[2], hi[2])], dtype=np.float64)
        self.est.pose_last = None
        self.last_pose = None
        self._guard_fail = 0
        self._frame = 0

    def _commit(self, pose):
        """Store the accepted CAD-to-camera pose and its centered-mesh equivalent for tracking."""
        self.est.pose_last = torch.as_tensor(pose @ self.original_from_centered, device=self.device, dtype=torch.float)
        self.last_pose = np.asarray(pose, dtype=np.float64)

    def _symmetry(self):
        """Return the bound symmetry group, or the identity group when symmetry handling is disabled."""
        return self.sym if self.cfg.enable_symmetry else SymmetryGroup.none()

    def _card_for_mesh(self):
        """The symmetry card of the bound mesh: from memory, from `card_dir`, or built now."""
        mesh = self.est.mesh
        v, f = self.vertices, self.faces
        cfg = self.cfg.as_dict()
        settings = sorted((key, value) for key, value in cfg.items() if key.startswith(("card_", "autosym_")))
        digest = hashlib.sha256(repr((self.diameter, settings)).encode())
        # Identical geometry can represent labelled or unlabelled versions of a part.
        for array in (v, f, *(mesh[key] for key in ("texture", "face_uv", "colors") if key in mesh)):
            array = np.ascontiguousarray(_numpy(array))
            digest.update(repr((array.shape, str(array.dtype))).encode())
            digest.update(array.data)
        key = digest.hexdigest()
        if key not in self._cards:
            path = None if self.card_dir is None else Path(self.card_dir) / f"card_{key}.json"
            if path is not None and path.exists():
                self._cards[key] = SymmetryCard.load(path)
            else:
                self._cards[key] = build_card(v, f, self.diameter, self.cfg, appearance=mesh_colours(mesh, v))
                if path is not None:
                    self._cards[key].save(path)
        return self._cards[key]

    def _near_active(self):
        """Check whether the current card and configuration enable near-symmetry handling."""
        return bool(self.card is not None and self.cfg.enable_near and self.cfg.enable_symmetry
                    and self.card.has_near)

    # ---- registration -------------------------------------------------------------
    def register(self, K, rgb, depth, ob_mask, iteration=5, reference=None, side_reference="reference"):
        """Stock v1 registration followed by the measured-geometry stage.

        `reference`: a previous trusted cam_T_obj. When given, the reported
        pose is the symmetry-equivalent closest to it (continuity across
        re-registrations). Without it a fixed canonical member is reported.
        `side_reference`: the pose whose side of a near symmetry is to be kept;
        by default the same as `reference`. `recover` passes None when the
        running track is no longer supported by the measurement: a lost track
        has no say about the side.
        """
        if reference is not None:
            reference = _numpy(reference, np.float64)
        if isinstance(side_reference, str):
            side_reference = reference
        elif side_reference is not None:
            side_reference = _numpy(side_reference, np.float64)
        cfg, est = self.cfg, self.est
        raw = np.ascontiguousarray(_numpy(depth, np.float32))
        raw = np.where(np.isfinite(raw), raw, 0.).astype(np.float32)
        mask = _numpy(ob_mask) > 0
        est.pose_last = None
        t0 = time.time()
        pose_v1 = _numpy(est.register(K=K, rgb=rgb, depth=raw.copy(), ob_mask=mask, iteration=iteration),
                             dtype=np.float64).reshape(4, 4)
        t_v1 = time.time() - t0
        if est.pose_last is None:
            self.last_pose = None
            return PoseResult(
                pose_v1,
                pose_v1,
                "insufficient_depth",
                False,
                {"reason": "fewer than four valid filtered depth pixels in the mask", "seconds_v1": t_v1},
            )
        t1 = time.time()
        bank = _numpy(est.poses, np.float64) @ self.centered_from_original
        scores = _numpy(est.scores, np.float64).reshape(-1)
        D = self.diameter
        sym = self._symmetry()
        if cfg.enable_modes:
            modes = cluster_modes(bank, scores, sym, self.pts, D, cfg.mode_tolerance_frac * D, cfg.max_modes)
        else:
            modes = [{"rep": 0, "size": 1, "score": float(scores[0]), "members": [0]}]
        poses_in = bank[[m["rep"] for m in modes]]
        poses_c = poses_in @ self.original_from_centered
        Kd = _numpy(K, np.float64)

        try:
            frame = self._mask_frame(Kd, raw, mask, rgb)
        except ValueError as exc:
            self._commit(pose_v1)
            return PoseResult(pose_v1, pose_v1, "v1_only", False, {"reason": str(exc), "seconds_v1": t_v1})
        roi, tau, noise, sigma_d = frame.roi, frame.tau, frame.noise, frame.sigma_d
        with torch.inference_mode():
            poses_out_c, ev_in, ev_out, icp_records = self._metric_step(frame, poses_c)
        poses_out = poses_out_c @ self.centered_from_original

        eligible = self._eligible(ev_out)
        pick = list(eligible)
        if self._near_active():
            # Nearly symmetric part: v1's winner fixes the side for the re-ranking, which may only
            # choose among the modes on that side. Whether the side itself is right is a separate
            # question, put to the side judges below: the whole-object cost cannot answer it.
            for j in range(1, len(modes)):
                if pick[j] and self.card.relation(poses_out[0], poses_out[j], cfg.autosym_min_angle_deg,
                                                  cfg.near_match_deg) is not None:
                    pick[j] = False
        if cfg.enable_rerank and len(modes) > 1:
            k, why = select_mode([e["cost"] for e in ev_out], pick, cfg, [e["mask_iou_visible"] for e in ev_out])
        else:
            k, why = 0, "rerank_disabled"
        final, ev, side = poses_out[k], ev_out[k], None
        if self._near_active():
            # Which side? Candidate modes on another side take part.
            others = [(poses_out[j], ev_out[j]) for j in range(len(modes)) if j != k and eligible[j]]
            with torch.inference_mode():
                final, ev, side = self._resolve_side(frame, final, ev, others, side_reference)

        auto = None
        if self.learner is not None and cfg.enable_symmetry and cfg.autosym_use_modes:
            auto = self._learn_from_modes(poses_out, ev_out, k)
            sym = self._symmetry()

        sym_info = None
        if not sym.is_trivial:
            if reference is not None:
                final, sym_info = sym.closest_to(final, reference)
                sym_info["rule"] = "closest_to_reference"
            else:
                final, sym_info = sym.canonical(final, self.canonical_rotation)
                sym_info["rule"] = "canonical"

        reasons = []
        if not ev["reliable"]:
            reasons.append("insufficient_depth_support")
        if ev["depth_inlier_frac"] < cfg.accept_min_inlier:
            reasons.append("depth_disagrees_with_cad")
        if ev["mask_iou_visible"] is not None and ev["mask_iou_visible"] < cfg.accept_min_iou:
            reasons.append("silhouette_mismatch")
        costs = sorted(e["cost"] for e in ev_out)
        diag = {
            "roi": list(roi),
            "tau_mm": tau * 1000.0,
            "diameter_m": D,
            "n_candidates": len(bank),
            "depth_noise_mm": None if noise is None else noise * 1000.0,
            "sigma_depth_mm": sigma_d * 1000.0,
            "modes": [
                {
                    "rep": m_["rep"],
                    "size": m_["size"],
                    "score": m_["score"],
                    "evidence_in": ev_in[b],
                    "evidence_out": ev_out[b],
                    "icp": icp_records[b],
                }
                for b, m_ in enumerate(modes)
            ],
            "selected_mode": int(k),
            "selection_reason": why,
            "selected_evidence": ev,
            "v1_winner_evidence": ev_in[0],
            "mode_cost_margin": float(costs[1] - costs[0]) if len(costs) > 1 else None,
            "symmetry": sym_info,
            "reject_reasons": reasons,
            "seconds_v1": t_v1,
            "seconds_fix": time.time() - t1,
        }
        if auto is not None:
            diag["autosym"] = {"group": sym.label, "pairs": auto}
        if side is not None:
            diag["side"] = side
        self._commit(final)
        self._guard_fail = 0
        return PoseResult(final, pose_v1, "ok", not reasons, diag, poses_in, poses_out)

    def _mask_frame(self, K, raw, mask, rgb=None):
        """Frame context for a registration: the region around the visible mask, with
        tolerances from the sensor roughness on the object. Raises ValueError on an empty mask."""
        cfg = self.cfg
        H, W = mask.shape
        roi = roi_from_mask(mask, cfg.roi_margin_frac, cfg.roi_margin_min_px)
        z = torch.as_tensor(crop_to_roi(raw, roi), device=self.device)
        m = torch.as_tensor(crop_to_roi(mask, roi, fill=False), device=self.device)
        m_icp = torch.as_tensor(crop_to_roi(self._icp_mask(mask), roi, fill=False), device=self.device)
        with torch.inference_mode():
            noise = depth_noise(z, m)
        fr = _Frame(K, H, W, roi, z, m, m_icp, noise, cfg.tau(self.diameter, noise),
                    cfg.sigma_depth(0. if noise is None else noise))
        fr.rgb, fr.depth = rgb, raw
        return fr

    def _v1_scores(self, fr, poses):
        """The frozen v1 scorer on given poses (original CAD frame) of one frame, with the
        depth prepared the way v1 prepares it. One score per pose; comparable within a call only."""
        poses_c = np.stack([np.asarray(p) @ self.original_from_centered for p in poses]).astype(np.float32)
        scores = self.est.score_poses(fr.K, fr.rgb, fr.depth, poses_c)
        return _numpy(scores, np.float64).reshape(-1).tolist()

    def _metric_step(self, fr, poses_c):
        """Evidence of each pose, then the metric step under each form of the prior; per pose
        keep the accepted result with the lowest evidence cost (or record why none was accepted).
        Poses are in v1's centred frame. Returns (poses_out, evidence_in, evidence_out, records)."""
        cfg = self.cfg
        renderer = self.renderer
        n = len(poses_c)
        ev_in = evidence(renderer.render(fr.K, fr.H, fr.W, fr.roi, poses_c)[0], fr.z, fr.m, fr.tau,
                         cfg.min_support_px, cfg.min_support_frac_of_mask, cfg.silhouette_band_px)
        poses_out_c = poses_c.copy()
        ev_out = [dict(e) for e in ev_in]
        records = [{"applied": False, "reasons": ["icp_disabled"]} for _ in range(n)]
        if cfg.enable_icp:
            records = [None] * n
            for prior in cfg.icp_priors:
                refined_c, info = refine(renderer, fr.K, fr.H, fr.W, fr.roi, fr.z, fr.m_icp, poses_c,
                                         self.pts_centered, self.diameter, fr.sigma_d, cfg, prior)
                ev_ref = evidence(renderer.render(fr.K, fr.H, fr.W, fr.roi, refined_c)[0], fr.z, fr.m, fr.tau,
                                  cfg.min_support_px, cfg.min_support_frac_of_mask, cfg.silhouette_band_px)
                for b in range(n):
                    reasons = self._icp_gates(info[b], ev_in[b], ev_ref[b])
                    record = dict(info[b], applied=not reasons, reasons=reasons, cost_after=ev_ref[b]["cost"])
                    if not reasons and ev_ref[b]["cost"] < ev_out[b]["cost"]:
                        poses_out_c[b] = refined_c[b]
                        ev_out[b] = ev_ref[b]
                        records[b] = record
                    elif records[b] is None or not records[b]["applied"]:
                        if records[b] is None or record["cost_after"] < records[b]["cost_after"]:
                            records[b] = record
        return poses_out_c, ev_in, ev_out, records

    # ---- nearly symmetric parts -----------------------------------------------------------
    def _other_sides(self, fr, pose, others, reference=None):
        """Poses on the other sides of `pose`, each fitted to the measurement: the counterpart
        under every near turn of the card, any of `others` ([(pose, evidence)], already
        fitted) that is such a counterpart, and, about a near axis of revolution, `pose`
        spun back to the spin of `reference`. One entry per side, the best supported."""
        cfg, card = self.cfg, self.card
        found = {}
        for q, ev in others:
            rel = card.relation(pose, q, cfg.autosym_min_angle_deg, cfg.near_match_deg)
            if rel is None:
                continue
            key = (rel["kind"], rel["index"])
            if key not in found or ev["cost"] < found[key]["ev"]["cost"]:
                found[key] = {
                    "kind": rel["kind"],
                    "index": rel["index"],
                    "pose": q,
                    "ev": ev,
                    "source": "candidate_mode",
                }
        synth = [(("turn", i), q) for i, q in card.counterparts(pose)]
        if reference is not None:
            rel = card.relation(reference, pose, cfg.autosym_min_angle_deg, cfg.near_match_deg)
            if rel is not None and rel["kind"] == "spin":
                synth.append((("spin", rel["index"]), pose @ inverse(rel["element"])))
        if synth:
            poses_c = np.stack([q @ self.original_from_centered for _, q in synth])
            out_c, _, ev_out, _ = self._metric_step(fr, poses_c)
            for (key, _), q_c, ev in zip(synth, out_c, ev_out):
                if key not in found or ev["cost"] < found[key]["ev"]["cost"]:
                    found[key] = {
                        "kind": key[0],
                        "index": key[1],
                        "pose": q_c @ self.centered_from_original,
                        "ev": ev,
                        "source": "counterpart",
                    }
        return list(found.values())

    def _focus(self, fr, pose_a, pose_b):
        """Compare observed depth and silhouette where the two rendered poses disagree."""
        poses_c = np.stack([pose_a @ self.original_from_centered, pose_b @ self.original_from_centered])
        depth = self.renderer.render(fr.K, fr.H, fr.W, fr.roi, poses_c)[0]
        return focused_evidence(depth[0], depth[1], fr.z, fr.m, fr.tau, self.cfg.silhouette_band_px,
                                self.cfg.near_focus_sliver_px)

    def _resolve_side(self, fr, pose, ev, others, reference):
        """Which side of a nearly symmetric part is this? Returns (pose, evidence, info).

        The home side is the one nearest `reference` (the running track), or the given pose
        when there is no reference. Each other side is represented by its best-fitting pose.
        Two poses fitted separately differ a little everywhere, which says nothing about the
        side, so each fit is compared with its own exact mirror under the near turn E:

            home fit  S  against  S @ E          (what the home alignment says)
            other fit O  against  O @ inv(E)     (what the other alignment says)

        Two judges look at each pair. Depth: within a pair the renders differ only where the
        part is not symmetric, and only those pixels are scored (`focused_evidence`). Colour,
        only where the card says the two sides are coloured differently: v1's own scorer
        ranks the pair on the image. A side loses only in its own best fit: the other side
        wins a check when, by either judge, the home fit loses to its mirror by the margin,
        the other fit does not lose to its own mirror, and the other fit is not clearly worse
        overall. The home side is confirmed when the other fit loses to its mirror. (Judging
        a fit against the mirror of the *other* fit favours whichever was fitted to the depth
        being scored.) Without a reference a won check decides
        at once. With one, the track changes side only after `near_switch_patience` checks
        on different frames, in a row, won by the same side; until then the home side is returned.
        """
        cfg, card = self.cfg, self.card
        entries = [{"kind": "given", "index": -1, "pose": pose, "ev": ev, "source": "selected"}] + self._other_sides(
            fr, pose, others, reference)
        if len(entries) == 1:
            return pose, ev, None
        home = 0
        if reference is not None:
            sym = self._symmetry()
            gaps = [sym.rotation_error_deg(e["pose"], reference) for e in entries]
            home = int(np.argmin(gaps))
            if gaps[home] > cfg.sudden_turn_deg:
                # The reference is on none of these sides (the track and this registration are
                # different poses altogether): there is no previous side to keep.
                reference, home = None, 0
        home_pose, home_evidence = entries[home]["pose"], entries[home]["ev"]
        tests, winner, best = [], None, 0.
        for j, other in enumerate(entries):
            if j == home:
                continue
            other_pose = other["pose"]
            rel = card.relation(home_pose, other_pose, cfg.autosym_min_angle_deg, cfg.near_match_deg)
            if rel is None:
                continue
            E = rel["element"]
            a = self._focus(fr, home_pose, home_pose @ E)
            b = self._focus(fr, other_pose @ inverse(E), other_pose)
            gap_a, gap_b = a["cost_a"] - a["cost_b"], b["cost_a"] - b["cost_b"]      # > 0: the other side explains better
            # A side loses only in its own best fit: the home fit to its mirror (gap_a), the other
            # fit to its mirror (gap_b). The other way round is biased, because each fit was moved
            # onto the very depth that is being scored.
            for_other = self._enough(a) and gap_a >= cfg.near_focus_margin
            for_home = self._enough(b) and gap_b <= -cfg.near_focus_margin
            strength = gap_a / cfg.near_focus_margin if for_other else 0.
            rgb_a = rgb_b = None
            if rel["colour_differs"] and cfg.near_rgb_margin > 0 and fr.rgb is not None:
                score = self._v1_scores(fr, [home_pose, home_pose @ E, other_pose @ inverse(E), other_pose])
                rgb_a, rgb_b = score[1] - score[0], score[3] - score[2]             # > 0: v1 ranks the other side higher
                for_home = for_home or rgb_b <= -cfg.near_rgb_margin
                if rgb_a >= cfg.near_rgb_margin:
                    for_other, strength = True, max(strength, rgb_a / cfg.near_rgb_margin)
            verdict = "undecided"
            if (for_other and not for_home and other["ev"]["reliable"]
                    and other["ev"]["cost"] <= home_evidence["cost"] + cfg.rerank_margin_abs):
                verdict = "other_side"
                if strength > best:
                    winner, best = j, strength
            elif for_home and not for_other:
                verdict = "home_side"
            tests.append(
                {
                    "kind": rel["kind"],
                    "index": rel["index"],
                    "turn_deg": rel["turn_deg"],
                    "source": other["source"],
                    "reason": rel["reason"],
                    "verdict": verdict,
                    "home_px": a["pixels"],
                    "home_gap": gap_a,
                    "other_px": b["pixels"],
                    "other_gap": gap_b,
                    "rgb_home_gap": rgb_a,
                    "rgb_other_gap": rgb_b,
                    "contested_share": max(a["contested_share"], b["contested_share"]),
                    "full_cost_home": home_evidence["cost"],
                    "full_cost_other": other["ev"]["cost"],
                }
            )
        chosen, switched, suspected = home, False, False
        if reference is None:
            self._votes = {}
            if winner is not None:
                chosen = winner
        elif winner is not None:
            # Count checks in a row won by the same other side (the same turn of the part).
            # Two checks on one frame (while tracking, then at its re-registration) are one look.
            turn = inverse(home_pose) @ entries[winner]["pose"]
            same = "turn" in self._votes and rotation_angle_deg(turn, self._votes["turn"]) <= cfg.near_match_deg
            if not (same and self._votes["frame"] == self._frame):
                self._votes = {"turn": turn, "count": self._votes["count"] + 1 if same else 1, "frame": self._frame}
            if self._votes["count"] >= cfg.near_switch_patience:
                if fr.m is not None:
                    chosen, switched, self._votes = winner, True, {}
                else:
                    # Without a mask the check sees less (no silhouette, and it is wrong about twice
                    # as often): it may only raise the suspicion. The switch needs one more win
                    # from a check that has a mask, i.e. a re-registration, which is asked for.
                    suspected = True
                    self._votes = {"turn": turn, "count": cfg.near_switch_patience - 1, "frame": -1}
        elif tests and all(t["verdict"] == "home_side" for t in tests):
            self._votes = {}
        info = {
            "home": entries[home]["source"],
            "chosen": entries[chosen]["source"],
            "switched": switched,
            "changed": chosen != 0,
            "resolved": bool(tests) and all(t["verdict"] != "undecided" for t in tests),
            "votes": self._votes.get("count", 0),
            "suspected": suspected,
            "tests": tests,
            "home_pose": home_pose.tolist(),
        }
        return entries[chosen]["pose"], entries[chosen]["ev"], info

    def _side_glance(self, fr, pose):
        """A cheap look while tracking: the tracked pose against its exact mirror under each
        near turn, without fitting anything. Returns (worth a full check?, info). A full check
        (`_resolve_side`) is worth its cost only when a mirror shows at least half the margin."""
        cfg, card = self.cfg, self.card
        mirrors = card.counterparts(pose)
        if not mirrors:
            return False, None
        poses_c = np.stack([pose @ self.original_from_centered] + [q @ self.original_from_centered for _, q in mirrors])
        depth = self.renderer.render(fr.K, fr.H, fr.W, fr.roi, poses_c)[0]
        tests, worth = [], False
        for n, (i, q) in enumerate(mirrors):
            a = focused_evidence(depth[0], depth[n + 1], fr.z, fr.m, fr.tau, cfg.silhouette_band_px,
                                 cfg.near_focus_sliver_px)
            gap = a["cost_a"] - a["cost_b"]
            for_home = self._enough(a) and gap <= -cfg.near_focus_margin
            worth = worth or (self._enough(a) and gap >= .5 * cfg.near_focus_margin)
            rgb = None
            if card.near[i].get("colour_differs") and cfg.near_rgb_margin > 0 and fr.rgb is not None:
                score = self._v1_scores(fr, [pose, q])
                rgb = score[1] - score[0]
                for_home = for_home or rgb <= -cfg.near_rgb_margin
                worth = worth or rgb >= .5 * cfg.near_rgb_margin
            tests.append(
                {
                    "kind": "turn",
                    "index": i,
                    "turn_deg": float(card.near[i].get("angle_deg", 0.0)),
                    "source": "mirror",
                    "reason": card.near[i].get("reason", "shape"),
                    "verdict": "home_side" if for_home else "undecided",
                    "home_px": a["pixels"],
                    "home_gap": gap,
                    "other_px": None,
                    "other_gap": None,
                    "rgb_home_gap": rgb,
                    "rgb_other_gap": None,
                    "contested_share": a["contested_share"],
                }
            )
        if not worth and all(t["verdict"] == "home_side" for t in tests):
            self._votes = {}
        info = {
            "home": "selected",
            "chosen": "selected",
            "switched": False,
            "changed": False,
            "glance": True,
            "suspected": False,
            "resolved": all(t["verdict"] != "undecided" for t in tests),
            "votes": self._votes.get("count", 0),
            "tests": tests,
            "home_pose": np.asarray(pose).tolist(),
        }
        return worth, info

    def _enough(self, focus):
        """Check that the distinguishing pixels meet both the count and coverage thresholds."""
        return focus["pixels"] >= max(self.cfg.near_focus_min_px, self.cfg.near_focus_min_frac * focus["covered_px"])

    def _icp_gates(self, info, ev_before, ev_after):
        """Return the reasons for rejecting an ICP correction, or an empty list if it passes."""
        cfg = self.cfg
        reasons = []
        if not ev_before["reliable"]:
            reasons.append("insufficient_depth_support")
        if not info["enough_pairs"]:
            reasons.append("too_few_surface_pairs")
        if info["rotation_deg"] > cfg.icp_max_rotation_deg:
            reasons.append("rotation_correction_too_large")
        if info["translation_mm"] > 1000. * cfg.max_translation(self.diameter):
            reasons.append("translation_correction_too_large")
        if ev_after["cost"] > ev_before["cost"] - max(cfg.icp_min_gain_abs, cfg.icp_min_gain_rel * ev_before["cost"]):
            reasons.append("evidence_not_clearly_better")
        if ev_after["depth_inlier_frac"] < cfg.accept_min_inlier:
            # Even after following the depth, most of it disagrees with the CAD: the depth map
            # (or the pose) is not trustworthy enough to act on, so v1's pose is left alone.
            reasons.append("depth_still_disagrees_with_cad")
        if (ev_before["mask_iou_visible"] is not None and ev_after["mask_iou_visible"] is not None
                and ev_after["mask_iou_visible"] < ev_before["mask_iou_visible"] - cfg.icp_max_iou_drop):
            reasons.append("silhouette_overlap_lost")
        return reasons

    # ---- automatic symmetry ---------------------------------------------------------
    def _supported(self, ev):
        """Check whether depth support, depth inliers and available silhouette overlap support a pose."""
        cfg = self.cfg
        return bool(ev is not None and ev["reliable"] and ev["depth_inlier_frac"] >= cfg.accept_min_inlier
                    and (ev["mask_iou_visible"] is None or ev["mask_iou_visible"] >= cfg.accept_min_iou))

    def _compare(self, ev_a, ev_b):
        """What the measurement says about two poses on the same frame: "similar" when both are
        supported and neither explains depth + silhouette clearly better (the re-ranking margin)."""
        if not (self._supported(ev_a) and self._supported(ev_b)):
            return "unsupported"
        gap = ev_a["cost"] - ev_b["cost"]
        if abs(gap) < max(self.cfg.rerank_margin_abs, self.cfg.rerank_margin_rel * min(ev_a["cost"], ev_b["cost"])):
            return "similar"
        return "first_better" if gap < 0 else "second_better"

    def _learn_from_modes(self, poses, evs, k):
        """Candidate modes far from the selected one that the measurement cannot tell from it
        are symmetry hypotheses; the CAD confirms or refuses each."""
        pairs = []
        for j in range(len(poses)):
            if j == k:
                continue
            angle = rotation_angle_deg(poses[k], poses[j])
            if angle < self.cfg.autosym_min_angle_deg:
                continue
            row = {
                "mode": j,
                "angle_deg": angle,
                "evidence": self._compare(evs[k], evs[j]),
                "cost_selected": evs[k]["cost"],
                "cost_other": evs[j]["cost"],
            }
            if row["evidence"] == "similar":
                row.update(self.learner.test_pair(poses[k], poses[j], "candidate_modes"))
            pairs.append(row)
        return pairs

    def _eligible(self, evs):
        """Modes whose evidence may be used: v1's winner needs depth support; any other mode
        must also have most of its depth agreeing with the CAD before it can displace the winner."""
        return [e["reliable"] and (k == 0 or e["depth_inlier_frac"] >= self.cfg.accept_min_inlier)
                for k, e in enumerate(evs)]

    def _icp_mask(self, mask):
        """Mask interior for surface pairing; back off the margin on thin objects."""
        for px in range(self.cfg.icp_mask_margin_px, 0, -1):
            inner = _erode(mask, px)
            if inner.sum() >= .5 * mask.sum():
                return inner
        return mask

    # ---- tracking -----------------------------------------------------------------
    def track_one(self, rgb, depth, K, iteration=3, ob_mask=None):
        """Stock v1 tracking step, kept on one symmetry branch and watched by a depth check.

        The mask is optional (v1 tracking is mask-free). When given it lets the
        periodic check include the silhouette.
        """
        cfg, est = self.cfg, self.est
        pose_v1 = _numpy(est.track_one(rgb=rgb, depth=depth, K=K, iteration=iteration),
                             dtype=np.float64).reshape(4, 4)
        pose = pose_v1
        diag = {}
        self._frame += 1
        check = cfg.guard_every > 0 and self._frame % cfg.guard_every == 0
        side_check = (self._near_active() and cfg.near_check_every > 0 and self._frame % cfg.near_check_every == 0)
        fr = ev = None
        if cfg.track_icp or check or side_check:
            try:
                with torch.inference_mode():
                    fr, depth_r = self._track_frame([pose], depth, K, ob_mask, rgb)
                    ev = evidence(depth_r, fr.z, fr.m, fr.tau, cfg.min_support_px, cfg.min_support_frac_of_mask,
                                  cfg.silhouette_band_px)[0]
                    if cfg.track_icp:
                        pose_c = pose @ self.original_from_centered
                        refined_c, info = refine(self.renderer, fr.K, fr.H, fr.W, fr.roi, fr.z, fr.m_icp, pose_c[None],
                                                 self.pts_centered, self.diameter, fr.sigma_d, cfg, cfg.icp_priors[0])
                        ev2 = evidence(self.renderer.render(fr.K, fr.H, fr.W, fr.roi, refined_c)[0], fr.z, fr.m,
                                       fr.tau, cfg.min_support_px, cfg.min_support_frac_of_mask,
                                       cfg.silhouette_band_px)[0]
                        why = self._icp_gates(info[0], ev, ev2)
                        diag["icp"] = dict(info[0], applied=not why, reasons=why)
                        if not why:
                            pose, ev = refined_c[0] @ self.centered_from_original, ev2
                diag["evidence"] = ev
                failed = ev["reliable"] and ev["cost"] > cfg.guard_max_cost
            except ValueError as exc:
                diag["evidence_error"] = str(exc)
                failed, fr, ev = True, None, None
            if check:
                self._guard_fail = self._guard_fail + 1 if failed else 0
        sym = self._symmetry()
        if not sym.is_trivial and self.last_pose is not None:
            pose, _ = sym.closest_to(pose, self.last_pose)
        if self.learner is not None and cfg.enable_symmetry and self.last_pose is not None:
            jump = rotation_angle_deg(pose, self.last_pose)
            if jump >= cfg.sudden_turn_deg:
                # A sudden turn between consecutive frames: ask the CAD whether it is a symmetry.
                rec = self.learner.test_pair(self.last_pose, pose, "jump_while_tracking")
                diag["autosym"] = dict(jump_deg=jump, **rec)
                if rec["verdict"] == "learned":
                    pose, _ = self._symmetry().closest_to(pose, self.last_pose)
        jump = 0. if self.last_pose is None else rotation_angle_deg(pose, self.last_pose)
        if cfg.jump_rule and jump >= cfg.sudden_turn_deg:
            pose, diag["jump"] = self._check_jump(pose, rgb, depth, K, ob_mask, jump)
        elif side_check and fr is not None and ev["reliable"]:
            # Nearly symmetric part: is the other side explaining the measurement better?
            # A cheap look first; the full check (which fits the other side) only if it shows something.
            with torch.inference_mode():
                worth, side = self._side_glance(fr, pose)
                if worth:
                    other, _, side = self._resolve_side(fr, pose, ev, [], pose)
            if side is not None:
                diag["side"] = side
                if side["switched"]:
                    pose = other
        if pose is not pose_v1:
            self._commit(pose)
        else:
            self.last_pose = pose
        needs = self._guard_fail >= cfg.guard_patience
        # A re-registration is asked for when the depth check failed, or when mask-free side checks
        # suspect the other side of a near symmetry (only a check with a mask may change side).
        diag["needs_reregistration"] = bool(needs or (diag.get("side") or {}).get("suspected"))
        return PoseResult(pose, pose_v1, "ok", not needs, diag)

    def _track_frame(self, poses, depth, K, ob_mask, rgb=None):
        """Frame context while tracking: the region around the projected model box of `poses`
        (original CAD frame), with tolerances from the sensor roughness on the first pose.
        Returns (frame, rendered depth of the first pose). Raises ValueError when the model
        is behind the camera or outside the image."""
        cfg = self.cfg
        raw = np.ascontiguousarray(_numpy(depth, np.float32))
        raw = np.where(np.isfinite(raw), raw, 0.).astype(np.float32)
        H, W = raw.shape
        Kd = _numpy(K, np.float64)
        uv = []
        for pose in poses:
            pose_c = pose @ self.original_from_centered
            cam = self.corners_centered @ pose_c[:3, :3].T + pose_c[:3, 3]
            if cam[:, 2].min() <= .01:
                raise ValueError("Model is behind or at the camera")
            uv.append((cam @ Kd.T)[:, :2] / cam[:, 2:3])
        roi = roi_from_points(np.concatenate(uv), (H, W), .1, 8)
        z = torch.as_tensor(crop_to_roi(raw, roi), device=self.device)
        mask = None if ob_mask is None else (_numpy(ob_mask) > 0)
        m = None if mask is None else torch.as_tensor(crop_to_roi(mask, roi, fill=False), device=self.device)
        m_icp = torch.ones_like(z, dtype=torch.bool) if mask is None else torch.as_tensor(
            crop_to_roi(self._icp_mask(mask), roi, fill=False), device=self.device)
        depth_r = self.renderer.render(Kd, H, W, roi, (poses[0] @ self.original_from_centered)[None])[0]
        noise = depth_noise(z, depth_r[0] > 1e-4 if m is None else m)
        fr = _Frame(Kd, H, W, roi, z, m, m_icp, noise, cfg.tau(self.diameter, noise),
                    cfg.sigma_depth(0. if noise is None else noise))
        fr.rgb, fr.depth = rgb, raw
        return fr, depth_r

    def _check_jump(self, pose, rgb, depth, K, ob_mask, jump):
        """A tracked pose turned by `sudden_turn_deg` or more within one frame. Fit the previous
        orientation to the new frame and keep it unless the turned pose explains the
        measurement clearly better (for the two sides of a near symmetry: on the contested
        pixels, repeatedly). Returns (pose, info)."""
        info = {"jump_deg": float(jump), "kept_previous": False}
        try:
            with torch.inference_mode():
                fr, _ = self._track_frame([pose, self.last_pose], depth, K, ob_mask, rgb)
                poses_c = np.stack([pose @ self.original_from_centered, self.last_pose @ self.original_from_centered])
                out_c, _, ev, _ = self._metric_step(fr, poses_c)
                turned, previous = out_c[0] @ self.centered_from_original, out_c[1] @ self.centered_from_original
                info.update(cost_turned=ev[0]["cost"], cost_previous=ev[1]["cost"])
                if self._near_active() and self.card.relation(self.last_pose, pose, self.cfg.autosym_min_angle_deg,
                                                              self.cfg.near_match_deg) is not None:
                    chosen, _, side = self._resolve_side(fr, turned, ev[0], [(previous, ev[1])], self.last_pose)
                    if side is not None:
                        info.update(rule="near_symmetry", side=side, kept_previous=not side["switched"])
                        return chosen, info
        except ValueError as exc:
            info["reason"] = str(exc)
            return pose, info
        says = self._compare(ev[1], ev[0])
        keep = self._supported(ev[1]) and says != "second_better"
        info.update(rule="evidence", kept_previous=bool(keep),
                    evidence={"first_better": "previous_better", "second_better": "turned_better"}.get(says, says))
        return (previous if keep else pose), info

    def recover(self, K, rgb, depth, ob_mask, iteration=5):
        """Re-register after the tracking check failed; keep the old track unless the new
        pose is clearly better supported. Returns (PoseResult, replaced: bool)."""
        cfg = self.cfg
        if self.last_pose is None or self.est.pose_last is None:
            raise RuntimeError("A registered pose is required for recovery")
        old_pose, old_state = self.last_pose, self.est.pose_last.clone()
        raw = np.ascontiguousarray(_numpy(depth, np.float32))
        mask = _numpy(ob_mask) > 0
        H, W = mask.shape
        Kd = _numpy(K, np.float64)
        old_ev = None
        try:
            roi = roi_from_mask(mask, cfg.roi_margin_frac, cfg.roi_margin_min_px)
            z = torch.as_tensor(crop_to_roi(raw, roi), device=self.device)
            m = torch.as_tensor(crop_to_roi(mask, roi, fill=False), device=self.device)
            with torch.inference_mode():
                old_ev = evidence(self.renderer.render(Kd, H, W, roi, (old_pose @ self.original_from_centered)[None])[0],
                                  z, m, cfg.tau(self.diameter, depth_noise(z, m)), cfg.min_support_px,
                                  cfg.min_support_frac_of_mask, cfg.silhouette_band_px)[0]
        except ValueError:
            pass
        # The side of a near symmetry is kept only from a track the measurement still supports.
        trusted = old_ev is not None and old_ev["reliable"] and old_ev["cost"] <= cfg.guard_max_cost
        try:
            result = self.register(K, rgb, depth, ob_mask, iteration=iteration, reference=old_pose,
                                   side_reference=old_pose if trusted else None)
        except Exception:
            self.est.pose_last, self.last_pose = old_state, old_pose
            raise
        new_ev = result.diag.get("selected_evidence")
        flip = None
        if result.status == "ok":
            # How far is the fresh registration from the track, and can the measurement tell them apart?
            raw = result.poses_out[result.diag["selected_mode"]]
            says = self._compare(old_ev, new_ev)
            flip = {
                "angle_before_symmetry_deg": rotation_angle_deg(raw, old_pose),
                "angle_deg": rotation_angle_deg(result.pose, old_pose),
                "evidence": {"first_better": "track_better", "second_better": "fresh_better"}.get(says, says),
                "cost_track": None if old_ev is None else old_ev["cost"],
                "cost_fresh": new_ev["cost"],
            }
            if self.learner is not None and cfg.enable_symmetry and flip["angle_deg"] >= cfg.autosym_min_angle_deg:
                rec = self.learner.test_pair(old_pose, result.pose, "fresh_registration_vs_track")
                flip["autosym"] = rec
                if rec["verdict"] == "learned":
                    # Same physical pose on the other branch: report it on the branch of the track.
                    mapped, info = self._symmetry().closest_to(result.pose, old_pose)
                    info["rule"] = "closest_to_reference"
                    result.pose, result.diag["symmetry"] = mapped, info
                    self._commit(mapped)
                    flip["angle_deg"] = rotation_angle_deg(mapped, old_pose)
        margin = cfg.rerank_margin_abs
        if flip is not None and old_ev is not None and flip["angle_deg"] >= cfg.sudden_turn_deg:
            # A sudden turn has to earn its place: the margin the re-ranking needs to overrule v1's winner.
            margin = max(margin, cfg.rerank_margin_rel * min(old_ev["cost"], new_ev["cost"]))
        better = (result.status == "ok" and new_ev is not None and new_ev["reliable"] and
                  (old_ev is None or not old_ev["reliable"] or new_ev["cost"] < old_ev["cost"] - margin))
        side = result.diag.get("side")
        if side is not None and side["switched"] and result.status == "ok" and new_ev["reliable"]:
            # A change of side was decided on the contested pixels, several checks in a row;
            # the whole-object margin above does not apply to it.
            better = True
        result.diag["recovery"] = {
            "replaced": bool(better),
            "previous_evidence": old_ev,
            "flip": flip,
            "margin": margin,
        }
        if not better:
            self.est.pose_last = old_state
            self.last_pose = old_pose
            self._guard_fail = 0
        return result, bool(better)
