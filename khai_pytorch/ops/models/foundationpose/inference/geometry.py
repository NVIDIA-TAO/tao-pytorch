# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Depth and silhouette evidence and point-to-plane refinement on aligned sensor rays.

The ROI helpers require only NumPy. Tensor operations load PyTorch when called.
"""
from importlib import import_module

import numpy as np


# ----------------------------------------------------------------------------
# Region of interest
# ----------------------------------------------------------------------------
def roi_from_mask(mask, margin_frac, margin_min_px):
    """Padded mask box, grown to multiples of 8 px (a rasteriser requirement).

    Returns pixel-edge integers (x0, y0, x1, y1). The box may extend past the
    image; `crop_to_roi` zero-pads there.
    """
    ys, xs = np.nonzero(mask)
    if len(xs) == 0:
        raise ValueError("Empty mask")
    return _grow_box(xs.min(), ys.min(), xs.max() + 1, ys.max() + 1, mask.shape, margin_frac, margin_min_px)


def roi_from_points(uv, shape, margin_frac, margin_min_px):
    """Return the padded pixel ROI around projected model-box corners for mask-free tracking."""
    x0, y0 = np.floor(uv.min(axis=0)).astype(int)
    x1, y1 = np.ceil(uv.max(axis=0)).astype(int) + 1
    return _grow_box(x0, y0, x1, y1, shape, margin_frac, margin_min_px)


def _grow_box(x0, y0, x1, y1, shape, margin_frac, margin_min_px):
    """Pad the box, clip it to the image, then round its width and height up to multiples of eight."""
    H, W = shape[:2]
    m = int(max(margin_min_px, round(margin_frac * max(x1 - x0, y1 - y0))))
    x0, y0 = max(0, int(x0) - m), max(0, int(y0) - m)
    x1, y1 = min(W, int(x1) + m), min(H, int(y1) + m)
    if x1 <= x0 or y1 <= y0:
        raise ValueError("Region of interest lies outside the image")
    x1 = x0 + int(np.ceil((x1 - x0) / 8.)) * 8
    y1 = y0 + int(np.ceil((y1 - y0) / 8.)) * 8
    return int(x0), int(y0), int(x1), int(y1)


def crop_to_roi(array, roi, fill=0):
    """Slice `array` (H,W) to the ROI, zero-padding where the ROI leaves the image."""
    x0, y0, x1, y1 = roi
    H, W = array.shape[:2]
    out = np.full((y1 - y0, x1 - x0), fill, dtype=array.dtype)
    xa, xb, ya, yb = max(x0, 0), min(x1, W), max(y0, 0), min(y1, H)
    if xb > xa and yb > ya:
        out[ya - y0:yb - y0, xa - x0:xb - x0] = array[ya:yb, xa:xb]
    return out


# ----------------------------------------------------------------------------
# Sensor noise
# ----------------------------------------------------------------------------
def depth_noise(z_obs, mask):
    """Sensor roughness on the object, in metres (None if it cannot be measured).

    Robust scale of each pixel's difference from the mean of its four
    neighbours. Unlike the residual to the model, this does not grow when
    the pose is wrong, so it can set tolerances before the fit is good.
    """
    v = (z_obs > 1e-3) & mask
    ok = v[1:-1, 1:-1] & v[:-2, 1:-1] & v[2:, 1:-1] & v[1:-1, :-2] & v[1:-1, 2:]
    if int(ok.sum()) < 50:
        return None
    lap = (z_obs[1:-1, 1:-1] - .25 * (z_obs[:-2, 1:-1] + z_obs[2:, 1:-1] + z_obs[1:-1, :-2] + z_obs[1:-1, 2:]))[ok]
    return float(1.4826 * (lap - lap.median()).abs().median() / 1.118)


# ----------------------------------------------------------------------------
# Evidence: how well does a pose explain what the sensor measured?
# ----------------------------------------------------------------------------
def _morph(mask, px, dilate):
    """Dilate or erode a binary mask with a square kernel of radius px."""
    if px <= 0:
        return mask
    F = import_module("torch.nn.functional")

    x = mask[None, None].float()
    k = 2 * px + 1
    if dilate:
        return F.max_pool2d(x, k, 1, px)[0, 0] > .5
    return (1. - F.max_pool2d(1. - x, k, 1, px))[0, 0] > .5


def evidence(depth_r, z_obs, mask, tau, min_support_px, min_support_frac, band_px=1):
    """Per-pose agreement between rendered CAD depth and the observation.

    depth_r: (B,h,w) rendered depth, 0 where the model is absent.
    z_obs:   (h,w) raw sensor depth, 0 where invalid.
    mask:    (h,w) bool visible-object mask, or None while tracking mask-free.

    Each counted pixel contributes a cost in [0, 1]:
      rendered, masked, valid depth   min(|dz|, tau) / tau
      masked but not rendered         1     (the pose leaves object pixels unexplained)
      rendered outside the mask       1 if the sensor sees clearly behind the model there,
                                      0.5 if the surface agrees but the mask does not,
                                      not counted if something nearer hides it (an occluder).
    A band of `band_px` either side of the mask outline is not counted in the two
    silhouette terms: masks and renders routinely disagree by a pixel, and for a
    thin object that would otherwise dominate.
    `cost` is the mean over counted pixels; lower is better. With no mask only the
    depth terms exist.

    `mask_iou_visible` is the silhouette overlap that ignores model pixels the camera
    cannot verify (hidden behind a nearer surface, or without a depth return), so a
    correctly posed but occluded object is not marked down for being occluded.
    """
    torch = import_module("torch")
    R = depth_r > 1e-4
    V = (z_obs > 1e-3)[None]
    dz = z_obs[None] - depth_r                      # > 0: the measured surface is behind the model
    M = R if mask is None else mask[None].expand_as(R)
    A = R & M & V
    absdz = dz.abs()
    cA = torch.where(A, (absdz / tau).clamp(max=1.), torch.zeros_like(absdz))
    num = cA.sum((1, 2))
    den = A.sum((1, 2)).float()
    if mask is not None:
        inner = _morph(mask, band_px, dilate=False)[None]
        outer = _morph(mask, band_px, dilate=True)[None]
        unexplained = inner & ~R
        outside = R & ~outer & V
        behind = outside & (dz > tau)
        ambiguous = outside & (absdz <= tau)
        num = num + unexplained.sum((1, 2)) + behind.sum((1, 2)) + .5 * ambiguous.sum((1, 2))
        den = den + unexplained.sum((1, 2)) + behind.sum((1, 2)) + ambiguous.sum((1, 2))
        inter = (R & M).sum((1, 2)).float()
        iou = inter / (R | M).sum((1, 2)).float().clamp(min=1.)
        verifiable = R & ~M & V & (dz >= -tau)
        iou_vis = inter / (M.sum((1, 2)).float() + verifiable.sum((1, 2)).float()).clamp(min=1.)
        mask_px = float(mask.sum())
    else:
        # Tracking without a mask: nearer returns are occluders, not errors.
        occluded = A & (dz < -tau)
        num = num - cA.masked_fill(~occluded, 0.).sum((1, 2))
        den = den - occluded.sum((1, 2))
        A = A & ~occluded
        iou = torch.full_like(num, float("nan"))
        iou_vis = iou
        mask_px = 0.
    support = A.sum((1, 2)).float()
    cost = torch.where(den > 0, num / den.clamp(min=1.), torch.ones_like(num))
    nan = torch.full_like(absdz, float("nan"))
    med_abs = torch.nanmedian(torch.where(A, absdz, nan).flatten(1), dim=1).values
    med_signed = torch.nanmedian(torch.where(A, dz, nan).flatten(1), dim=1).values
    inlier = (A & (absdz < .5 * tau)).sum((1, 2)).float() / support.clamp(min=1.)
    in_front = (A & (dz > tau)).sum((1, 2)).float() / support.clamp(min=1.)
    need = torch.maximum(torch.full_like(support, float(min_support_px)),
                         R.sum((1, 2)).float() * min_support_frac if mask is None
                         else torch.full_like(support, min_support_frac * mask_px))
    out = []
    for b in range(len(cost)):
        out.append(
            {
                "cost": float(cost[b]),
                "mask_iou": _num(iou[b]),
                "mask_iou_visible": _num(iou_vis[b]),
                "depth_support_px": int(support[b]),
                "depth_inlier_frac": float(inlier[b]),
                "depth_median_abs_mm": _num(med_abs[b] * 1000.0),
                "depth_median_signed_mm": _num(med_signed[b] * 1000.0),
                "model_in_front_frac": float(in_front[b]),
                "rendered_px": int(R[b].sum()),
                "reliable": bool(support[b] >= need[b]),
                "tau_mm": float(tau * 1000.0),
            }
        )
    return out


def _num(x):
    """Return the scalar as a float, or None when it is nonfinite."""
    x = float(x)
    return x if np.isfinite(x) else None


def focused_evidence(depth_a, depth_b, z_obs, mask, tau, band_px=1, sliver_px=0):
    """Two poses compared only where they predict something different, and only by what a
    depth sensor cannot get wrong.

    For a nearly symmetric part the two candidate poses agree over most of the image, and a
    cost averaged over the whole object hides the small region that tells them apart. Here a
    pixel is *contested* when both poses cover it with depths more than tau apart, or when
    only one pose covers it and the other pose's outline is more than `sliver_px` away
    (thinner strips are below what masks and depth edges can be trusted for).

    What counts against a pose on a contested pixel is deliberately one-sided. A depth sensor
    misses and fills in small features (a row of holes reads as a flat face), and something
    may stand in front of the part; what it cannot do is see through a solid. So:

      seen through        the pose puts a surface there and the measured depth lies more than
                          tau behind it                                                    1
      left uncovered      (with a mask) the pixel is inside the object mask, by more than
                          `band_px`, and the pose covers nothing there                      1
      anything else       including a measured surface in front of the pose's surface       0

    The symmetric version (truncated |dz|) preferred the wrong side of a foam brick in half
    the frames: its holes are in the CAD but not in the depth map, so the true pose paid for
    them and the mirror, which shows a flat face there, did not.

    depth_a, depth_b: (h,w) rendered depths, 0 where the model is absent. Returns the number
    of counted pixels, the share of them that count against each pose, and how much is contested.
    """
    Ra, Rb = depth_a > 1e-4, depth_b > 1e-4
    V = z_obs > 1e-3
    contested = ((Ra & Rb & ((depth_a - depth_b).abs() > tau))
                 | (Ra & ~_morph(Rb, sliver_px, dilate=True)) | (Rb & ~_morph(Ra, sliver_px, dilate=True)))
    counted = contested & V
    against_a = Ra & V & (z_obs - depth_a > tau)
    against_b = Rb & V & (z_obs - depth_b > tau)
    if mask is not None:
        inner = _morph(mask, band_px, dilate=False)
        counted = counted | (contested & inner)
        against_a = against_a | (~Ra & inner)
        against_b = against_b | (~Rb & inner)
    n = float(counted.sum())
    covered = float((Ra | Rb).sum())
    return {
        "pixels": int(n),
        "cost_a": float((against_a & counted).sum()) / max(n, 1.0),
        "cost_b": float((against_b & counted).sum()) / max(n, 1.0),
        "contested_px": int(contested.sum()),
        "covered_px": int(covered),
        "contested_share": float(contested.sum()) / max(covered, 1.0),
    }


# ----------------------------------------------------------------------------
# Projective point-to-plane refinement
# ----------------------------------------------------------------------------
def refine(renderer, K, H, W, roi, z_obs, mask_icp, poses_centered, pts_centered, diameter, sigma_d, cfg,
           prior="points"):
    """Move each pose so the CAD surface meets the measured surface along the viewing rays.

    Data term (projective point-to-plane): an observed pixel is paired with the
    model point rendered at the same pixel; the residual is the distance from the
    observed point to the model's tangent plane, robustly weighted, in units of
    the sensor noise `sigma_d`.

    Prior, anchored at the *starting* pose. v1 has already aligned the object in
    the image, to roughly one pixel of its 160 px crop. Depth measures distance
    along a ray; what it says about sideways position comes from edge and
    grazing pixels, which ToF and stereo measure worst. So sideways motion is
    tied to the start with standard deviation `cfg.sigma_lateral(...)`, in one
    of two forms:

      "points"  sampled model points (`pts_centered`) may not move perpendicular
                to their own viewing rays. Acting on the object's own points, it
                stays correct for a plate seen obliquely, and it also resists
                spin within the surface. On a thick part it also resists tilt,
                because tilting a thick part moves its points sideways.
      "frame"   only the object as a whole is held: its two shifts perpendicular
                to the central viewing ray and its roll about that ray. Tilt is
                free whatever the thickness, but for an oblique elongated part
                the roll term opposes a correction about the long axis.

    Neither is right for every shape, so the caller runs both and keeps whichever
    the measurement supports better. A much weaker isotropic term
    (`cfg.icp_weak_frac` of the diameter, on six anchor points) only keeps
    directions the surface does not constrain at all, such as the rotation of a
    sphere, where they were.

    Each iteration solves the 6-DoF normal equations of data + prior about the
    object centre. Returns refined centred poses (B,4,4 float64 numpy) and one
    info dict per pose. No acceptance decision is made here.
    """
    torch = import_module("torch")
    F = import_module("torch.nn.functional")
    dev = z_obs.device
    T = torch.as_tensor(np.asarray(poses_centered), device=dev, dtype=torch.float64).clone()
    B = len(T)
    x0, y0, x1, y1 = roi
    us = torch.arange(x0, x1, device=dev, dtype=torch.float32)
    vs = torch.arange(y0, y1, device=dev, dtype=torch.float32)
    rays = torch.stack([(us[None, :] - float(K[0, 2])) / float(K[0, 0]) + 0 * vs[:, None],
                        (vs[:, None] - float(K[1, 2])) / float(K[1, 1]) + 0 * us[None, :],
                        torch.ones(len(vs), len(us), device=dev)], dim=-1)
    p_obs = rays * z_obs[..., None]
    valid_o = z_obs > 1e-3
    radius = .5 * float(diameter)
    gate0 = cfg.gate_start(diameter)
    cos_min = float(np.cos(np.radians(cfg.icp_max_incidence_deg)))
    step_rot = float(np.radians(cfg.icp_step_max_deg))
    step_t = cfg.icp_step_max_frac * float(diameter)
    sig_d2 = float(sigma_d) ** 2

    T0 = T.clone()
    c0 = T0[:, :3, 3]
    d = F.normalize(c0, dim=-1)
    # Weak isotropic prior: six anchors carried with the object, centre +- radius along three axes.
    helper = torch.zeros_like(d)
    helper[:, 0] = 1.
    helper[d[:, 0].abs() > .9] = torch.tensor([0., 1., 0.], device=dev, dtype=torch.float64)
    e1 = F.normalize(torch.cross(d, helper, dim=-1), dim=-1)
    e2 = torch.cross(d, e1, dim=-1)
    anchors_cam = torch.stack([c0 + radius * e1, c0 - radius * e1, c0 + radius * e2, c0 - radius * e2,
                               c0 + radius * d, c0 - radius * d], dim=1)                        # (B,6,3)
    anchors_obj = torch.einsum("bji,bnj->bni", T0[:, :3, :3], anchors_cam - c0[:, None, :])       # R0^T (p - t0)
    P = torch.eye(3, device=dev, dtype=torch.float64)[None] - d[:, :, None] * d[:, None, :]       # (B,3,3)
    # Lateral prior: points carried with the object, and the direction along which each may move freely.
    if prior == "points":
        pts = torch.as_tensor(np.asarray(pts_centered), device=dev, dtype=torch.float64)[None].expand(B, -1, -1)
        q0 = torch.einsum("bij,bnj->bni", T0[:, :3, :3], pts) + c0[:, None, :]
        d0 = F.normalize(q0, dim=-1)                       # each point's own viewing ray
    elif prior == "frame":
        pts, q0 = anchors_obj[:, :4], anchors_cam[:, :4]
        d0 = d[:, None, :].expand(B, 4, 3)                 # the central viewing ray for all four
    else:
        raise ValueError(f"Unknown prior: {prior}")
    sig_l = torch.tensor([cfg.sigma_lateral(diameter, max(float(c0[b, 2]), 1e-3), float(K[0, 0]))
                          for b in range(B)], device=dev, dtype=torch.float64)
    sig_w = cfg.icp_weak_frac * float(diameter)
    eye6 = torch.eye(6, device=dev, dtype=torch.float64)[None]

    def jac(a):
        """d(point)/d(xi') for points at offsets `a` from the centre; xi' = (omega * radius, v)."""
        A = torch.zeros(*a.shape[:2], 3, 6, device=dev, dtype=torch.float64)
        A[..., 0, 1], A[..., 0, 2] = a[..., 2] / radius, -a[..., 1] / radius                     # -skew(a) / r
        A[..., 1, 0], A[..., 1, 2] = -a[..., 2] / radius, a[..., 0] / radius
        A[..., 2, 0], A[..., 2, 1] = a[..., 1] / radius, -a[..., 0] / radius
        A[..., 0, 3] = A[..., 1, 4] = A[..., 2, 5] = 1.
        return A

    gate = torch.full((B,), gate0, device=dev)
    done = torch.zeros(B, dtype=torch.bool, device=dev)
    n_base0 = None
    last = {
        "n_pair": torch.zeros(B, device=dev),
        "s": torch.full((B,), float("nan"), device=dev),
        "evals": torch.zeros(B, 6, device=dev, dtype=torch.float64),
    }
    iterations = torch.zeros(B, device=dev)
    for it in range(cfg.icp_iterations):
        depth_r, xyz, nrm = renderer.render(K, H, W, roi, T.float())
        nrm = F.normalize(nrm, dim=-1)
        valid_r = depth_r > 1e-4
        cosi = (nrm * F.normalize(xyz, dim=-1)).sum(-1).abs()
        base = valid_r & valid_o[None] & mask_icp[None] & (cosi > cos_min)
        if n_base0 is None:
            n_base0 = base.sum((1, 2)).float()
            need = torch.clamp(cfg.icp_min_pair_frac * n_base0, min=float(cfg.icp_min_pairs))
        dz = z_obs[None] - depth_r
        e = (nrm * (p_obs[None] - xyz)).sum(-1)
        pair = base & (dz.abs() < gate[:, None, None])
        n_pair = pair.sum((1, 2)).float()
        abs_e = e.abs()
        s = 1.4826 * torch.nanmedian(torch.where(pair, abs_e, torch.full_like(abs_e, float("nan"))).flatten(1),
                                     dim=1).values
        s = torch.nan_to_num(s, nan=float(sigma_d)).clamp(min=float(sigma_d))
        if cfg.icp_kernel == "tukey":
            ratio = (abs_e / (4.685 * s[:, None, None])).clamp(max=1.)
            w = torch.where(pair, (1. - ratio ** 2) ** 2, torch.zeros_like(abs_e))
        else:
            w = torch.where(pair, (1.345 * s[:, None, None] / abs_e.clamp(min=1e-9)).clamp(max=1.),
                            torch.zeros_like(abs_e))
        centre = T[:, :3, 3]
        lever = xyz - centre[:, None, None, :].float()
        J = torch.cat([torch.cross(lever, nrm, dim=-1) / radius, nrm], dim=-1).flatten(1, 2)   # (B,P,6)
        wf, ef = w.flatten(1), e.flatten(1)
        JW = J * wf[..., None]
        n_w = wf.sum(1).double().clamp(min=1.)
        Hraw = torch.einsum("bpi,bpj->bij", JW, J).double() / n_w[:, None, None]
        Hd = Hraw / sig_d2
        gd = torch.einsum("bpi,bp->bi", JW, ef).double() / (n_w[:, None] * sig_d2)

        # Lateral prior: u = current - start, dq = A xi'.
        a = torch.einsum("bij,bnj->bni", T[:, :3, :3], pts)                                      # q - centre
        u = a + centre[:, None, :] - q0
        A = jac(a)
        PA = A - d0[..., None] * torch.einsum("bnk,bnkj->bnj", d0, A)[:, :, None, :]
        Pu = u - d0 * (d0 * u).sum(-1, keepdim=True)
        wl = 1. / (pts.shape[1] * sig_l ** 2)
        Hp = torch.einsum("bnki,bnkj->bij", PA, PA) * wl[:, None, None]
        gp = -torch.einsum("bnki,bnk->bi", PA, Pu) * wl[:, None]
        # Weak isotropic prior on the six anchors.
        aw = torch.einsum("bij,bnj->bni", T[:, :3, :3], anchors_obj)
        uw = aw + centre[:, None, :] - anchors_cam
        Aw = jac(aw)
        Hp = Hp + torch.einsum("bnki,bnkj->bij", Aw, Aw) / (6. * sig_w ** 2)
        gp = gp - torch.einsum("bnki,bnk->bi", Aw, uw) / (6. * sig_w ** 2)

        step = torch.linalg.solve(Hd + Hp + 1e-9 * eye6, (gd + gp)[..., None])[..., 0]
        omega, v = step[:, :3] / radius, step[:, 3:]
        scale = torch.minimum(step_rot / omega.norm(dim=1).clamp(min=1e-12),
                              step_t / v.norm(dim=1).clamp(min=1e-12)).clamp(max=1.)
        omega, v = omega * scale[:, None], v * scale[:, None]
        ok = (~done) & (n_pair >= need)
        if ok.any():
            Tn = T.clone()
            Tn[:, :3, :3] = _exp_so3(omega) @ T[:, :3, :3]
            Tn[:, :3, 3] = T[:, :3, 3] + v
            T = torch.where(ok[:, None, None], Tn, T)
        small = (omega.norm(dim=1) < 2e-5) & (v.norm(dim=1) < 2e-5)
        last["n_pair"] = torch.where(done, last["n_pair"], n_pair)
        last["s"] = torch.where(done, last["s"], s)
        last["evals"] = torch.where(done[:, None], last["evals"], torch.linalg.eigvalsh(Hraw))
        iterations = iterations + (~done).float()
        done = done | small | (n_pair < need)
        gate_end = (3. * s).clamp(min=cfg.icp_gate_end_min, max=cfg.icp_gate_end_max)
        frac = min(1., (it + 1) / max(1., .6 * (cfg.icp_iterations - 1)))
        gate = gate0 * (gate_end / gate0) ** frac
        if bool(done.all()):
            break

    dT = T @ torch.linalg.inv(T0)
    cos = ((dT[:, :3, :3].diagonal(dim1=1, dim2=2).sum(1) - 1.) * .5).clamp(-1., 1.)
    rot_deg = torch.rad2deg(torch.arccos(cos))
    shift = T[:, :3, 3] - c0
    lateral_shift = torch.einsum("bij,bj->bi", P, shift).norm(dim=1)
    along_shift = (shift * d).sum(-1)
    # Roll about the line of sight: component of the rotation vector along d.
    rv = torch.stack([dT[:, 2, 1] - dT[:, 1, 2], dT[:, 0, 2] - dT[:, 2, 0], dT[:, 1, 0] - dT[:, 0, 1]], dim=1) * .5
    sin = rv.norm(dim=1).clamp(min=1e-12)
    rotvec = rv / sin[:, None] * torch.deg2rad(rot_deg)[:, None]
    roll_deg = torch.rad2deg((rotvec * d).sum(-1))
    info = []
    for b in range(B):
        info.append(
            {
                "pairs": int(last["n_pair"][b]),
                "pairs_needed": int(need[b]),
                "candidate_pairs": int(n_base0[b]),
                "residual_scale_mm": _num(last["s"][b] * 1000.0),
                "sigma_depth_mm": float(sigma_d) * 1000.0,
                "sigma_lateral_mm": float(sig_l[b]) * 1000.0,
                "prior": prior,
                "information_per_pair": [float(x) for x in last["evals"][b]],
                "iterations": int(iterations[b]),
                "rotation_deg": float(rot_deg[b]),
                "translation_mm": float(shift[b].norm() * 1000.0),
                "lateral_shift_mm": float(lateral_shift[b] * 1000.0),
                "along_ray_shift_mm": float(along_shift[b] * 1000.0),
                "roll_deg": float(roll_deg[b]),
                "tilt_deg": float(torch.sqrt((rot_deg[b] ** 2 - roll_deg[b] ** 2).clamp(min=0.0))),
                "enough_pairs": bool(last["n_pair"][b] >= need[b]),
            }
        )
    return T.cpu().numpy(), info


def _exp_so3(w):
    """Batched Rodrigues formula, (B,3) -> (B,3,3), float64."""
    torch = import_module("torch")
    theta = w.norm(dim=1).clamp(min=1e-12)
    k = w / theta[:, None]
    Kx = torch.zeros(len(w), 3, 3, dtype=w.dtype, device=w.device)
    Kx[:, 0, 1], Kx[:, 0, 2] = -k[:, 2], k[:, 1]
    Kx[:, 1, 0], Kx[:, 1, 2] = k[:, 2], -k[:, 0]
    Kx[:, 2, 0], Kx[:, 2, 1] = -k[:, 1], k[:, 0]
    eye = torch.eye(3, dtype=w.dtype, device=w.device)[None]
    s, c = torch.sin(theta)[:, None, None], torch.cos(theta)[:, None, None]
    return eye + s * Kx + (1. - c) * (Kx @ Kx)
