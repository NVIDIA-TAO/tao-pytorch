# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Group v1's refined candidates into distinct pose modes (numpy only).

v1 refines 252 hypotheses and many of them converge onto the same few
solutions. Scoring those near-duplicates against each other is what lets
frame noise flip the winner between solutions. Working with one
representative per mode gives the geometric stage a short, diverse list.
"""
import numpy as np


def sample_points(vertices, n, seed=0):
    """Deterministic subset of model vertices used for pose distances."""
    vertices = np.asarray(vertices, dtype=np.float64)
    if len(vertices) <= n:
        return vertices.copy()
    rng = np.random.RandomState(seed)
    return vertices[np.sort(rng.choice(len(vertices), size=n, replace=False))]


def cluster_modes(poses, scores, symmetry, pts, diameter, tolerance, max_modes):
    """Leader clustering in descending score order.

    `poses` (N,4,4) must already be sorted by descending `scores` and be
    expressed in the original CAD frame. A candidate joins the first mode
    whose representative it matches within `tolerance` (largest sampled
    point displacement, minimised over the declared symmetries). Clustering
    stops once `max_modes` exist because later modes are never used.
    """
    poses = np.asarray(poses, dtype=np.float64)
    scores = np.asarray(scores, dtype=np.float64).reshape(-1)
    free = np.ones(len(poses), dtype=bool)
    modes = []
    for i in range(len(poses)):
        if not free[i]:
            continue
        idx = np.flatnonzero(free)
        d = symmetry.displacement_to(poses[idx], poses[i], pts, diameter)
        members = idx[d <= tolerance]
        free[members] = False
        modes.append(
            {"rep": int(i), "size": len(members), "score": float(scores[i]), "members": [int(m) for m in members]}
        )
        if len(modes) >= max_modes:
            break
    return modes


def select_mode(costs, reliable, cfg, ious=None):
    """Which mode to report, given one evidence cost per mode (lower is better).

    Mode 0 is v1's own winner and stays unless measured geometry clearly prefers
    another mode. "Clearly" means all of:
      * the other mode's cost is lower by the re-rank margin;
      * it does not overlap the mask less (within `rerank_max_iou_drop`);
      * and either its silhouette overlap is actually better (by
        `rerank_min_iou_gain`), or the cost gain is large (the strong margin).
    The last condition matters for flat parts: after refinement two modes that
    differ only by a slide along the surface fit the depth equally well, so a
    small cost difference between them is not evidence about position.
    Returns (index, reason).
    """
    costs = np.asarray(costs, dtype=np.float64)
    reliable = np.asarray(reliable, dtype=bool)
    if not reliable[0]:
        return 0, "winner_evidence_unreliable"
    have_iou = ious is not None and ious[0] is not None
    margin = max(cfg.rerank_margin_abs, cfg.rerank_margin_rel * costs[0])
    strong = max(cfg.rerank_strong_margin_abs, cfg.rerank_strong_margin_rel * costs[0])
    best, best_cost, blocked = 0, costs[0], False
    for k in range(1, len(costs)):
        if not reliable[k] or costs[k] >= best_cost:
            continue
        gain = costs[0] - costs[k]
        if gain < margin:
            blocked = True
            continue
        if have_iou:
            if ious[k] is None or ious[k] < ious[0] - cfg.rerank_max_iou_drop:
                continue
            if ious[k] < ious[0] + cfg.rerank_min_iou_gain and gain < strong:
                blocked = True
                continue
        best, best_cost = k, costs[k]
    if best:
        return best, "evidence_prefers_other_mode"
    return 0, ("margin_not_reached" if blocked else "winner_has_best_evidence")
