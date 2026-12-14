# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Compose the candidate-render and observed RGB+XYZ branches of FoundationPose v1."""
import math
from functools import partial

import torch

from khai_pytorch.ops.models.foundationpose.dataloader.rasterize import rasterize
from khai_pytorch.ops.models.foundationpose.dataloader.sampling import (
    _pixel_grid,
    _warp,
)
from khai_pytorch.ops.models.foundationpose.dataloader.training_crop import (
    crop_observation,
)


def _observed(rgb, depth, K, transform, size, kind):
    """Crop the measured RGB and backprojected camera XYZ for each candidate."""
    image = _warp(rgb, transform, (size, size), "bilinear")
    height, width = depth.shape[-2:]
    if kind == "scorer":
        # The released scorer first returns the nearest-neighbour crop to the
        # original camera plane, then backprojects Z, then samples XYZ again.
        cropped = _warp(depth, transform, (size, size), "nearest")
        depth = _warp(cropped, transform.inverse(), (height, width), "nearest")
    rays = _pixel_grid(height, width, depth.device) @ K.inverse().T
    xyz = rays.permute(2, 0, 1)[None] * depth
    xyz = torch.where(depth >= 0.001, xyz, 0)
    return image, _warp(xyz, transform, (size, size), "nearest")


def _pack(rgb, xyz, poses, diameter, kind):
    """Stack RGB with radius-normalized, pose-relative XYZ and zero invalid coordinates."""
    relative = (xyz - poses[:, :3, 3, None, None]) * (2 / diameter)
    invalid = (xyz[:, 2:3] < (0.1 if kind == "scorer" else 0.001)) | (relative.abs() >= 2)
    return torch.cat((rgb, relative.masked_fill(invalid | ~relative.isfinite(), 0)), dim=1)


def _pairs(item, poses, kind, size, ratio, K, observation):
    """Build aligned rendered and observed crops, leaving invalid pose windows zero."""
    mesh = item["mesh"]
    diameter = mesh["diameter"]
    # The native square is defined by projecting camera-aligned offsets about
    # the hypothesis translation and rounding all four endpoints separately.
    with torch.no_grad():
        t = poses[:, :3, 3]
        proj = t @ K.T
        z = t[:, 2].clamp_min(0.001)
        center = proj[:, :2] / z[:, None]
        radius = K[:2, :2].abs().max() * (diameter * ratio / 2) / z
        lo = (center - radius[:, None]).round()
        hi = (center + radius[:, None]).round()
        good = (t[:, 2] > 0.001) & ((hi - lo) > 0).all(dim=1)
        ids = good.nonzero(as_tuple=True)[0]
        scale = size / (hi[ids] - lo[ids])
        tf = torch.eye(3, device=t.device).repeat(len(ids), 1, 1)
        tf[:, 0, 0], tf[:, 1, 1] = scale.unbind(1)
        tf[:, :2, 2] = -lo[ids] * scale
        # Released rasterizer uses the inverse-transformed pixel corners 0,
        # size-1 as viewport endpoints; observed warp uses the size-scaled tf.
        render_tf = tf.clone()
        render_tf[:, :2] *= size / (size - 1)
    empty = poses.new_zeros((len(poses), 6, size, size))
    if not len(ids):
        return empty, empty
    selected = poses[ids]
    color, xyz = rasterize(mesh, selected, render_tf @ K, size)
    observed, measured_xyz = observation(tf, size)
    return (empty.index_copy(0, ids, _pack(color, xyz, selected, diameter, kind)),
            empty.index_copy(0, ids, _pack(observed, measured_xyz, selected, diameter, kind)))


def render_pairs(item, poses, kind, size=160, crop_ratio=None, *, training=False):
    """Return (candidate A, observation B), each shaped (N, 6, size, size).

    Poses map the *centered metric mesh* into the OpenCV camera. The returned
    tensors follow the pose device. Each branch contains RGB in [0,1] and
    metric camera XYZ relative to the candidate origin, divided by mesh radius.
    Set training=True for the archived OpenCV training crops. The default uses
    the released inference head's observation transform. Discrete visibility
    and rounded crop bounds are held fixed in backprop.
    """
    if kind not in ("refiner", "scorer"):
        raise ValueError(f"Unknown FoundationPose head {kind!r}")
    if type(size) is not int or size < 2:
        raise ValueError("size must be an integer >= 2")
    if poses.ndim != 3 or poses.shape[1:] != (4, 4) or not len(poses) or not poses.isfinite().all():
        raise ValueError("poses must be a nonempty finite N x 4 x 4 tensor")
    ratio = (1.2 if kind == "refiner" else 1.1) if crop_ratio is None else float(crop_ratio)
    if not math.isfinite(ratio) or ratio <= 0:
        raise ValueError("crop_ratio must be positive and finite")
    with torch.autocast(device_type=poses.device.type, enabled=False):
        K = item["K"].to(poses.device).float()
        if training:
            observation = partial(crop_observation, item["rgb"].detach().cpu().numpy(),
                                  item["depth"].detach().cpu().float().numpy(), K)
        else:
            rgb = item["rgb"].to(poses.device).permute(2, 0, 1)[None].float() / 255
            depth = item["depth"].to(poses.device).float()[None, None]
            observation = partial(_observed, rgb, depth, K, kind=kind)
        # Bound temporary source-resolution XYZ and per-hypothesis mesh tensors.
        chunks = [_pairs(item, block, kind, size, ratio, K, observation) for block in poses.float().split(8)]
        return tuple(torch.cat(branches) for branches in zip(*chunks))
