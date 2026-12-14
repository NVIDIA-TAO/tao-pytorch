# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""FoundationPose registration and tracking with the trained KHAI RGB-D heads."""
import math
import operator

import numpy as np
import torch
from torch.nn import functional as F

from khai_pytorch.ops.models.foundationpose.dataloader.rasterize import rasterize
from khai_pytorch.ops.models.foundationpose.dataloader.render import render_pairs
from khai_pytorch.ops.models.foundationpose.model import apply_refinement


def rotation_grid(symmetry_tfs=None):
    """The released 42 icosphere views, six in-plane rotations, and 30° clustering."""
    phi = (1 + math.sqrt(5)) / 2
    vertices = np.array([(-1, phi, 0), (1, phi, 0), (-1, -phi, 0), (1, -phi, 0),
                         (0, -1, phi), (0, 1, phi), (0, -1, -phi), (0, 1, -phi),
                         (phi, 0, -1), (phi, 0, 1), (-phi, 0, -1), (-phi, 0, 1)])
    vertices /= np.linalg.norm(vertices, axis=1, keepdims=True)
    # The first subdivision adds the normalized midpoint of every edge. The
    # released trimesh primitive orders edges by larger then smaller vertex ID.
    hi, lo = np.nonzero(np.tril(np.isclose(vertices @ vertices.T, 1 / math.sqrt(5)), -1))
    mid = vertices[hi] + vertices[lo]
    directions = np.concatenate((vertices, mid / np.linalg.norm(mid, axis=1, keepdims=True)))
    z = -directions
    x = np.cross([0., 0., 1.], z)
    x[(x == 0).all(axis=1)] = [1., 0., 0.]
    x /= np.linalg.norm(x, axis=1, keepdims=True)
    camera = np.stack((x, np.cross(z, x), z), axis=-1)
    roll = np.tile(np.eye(3), (6, 1, 1))
    a = np.arange(6) * math.pi / 3
    roll[:, 0, 0] = roll[:, 1, 1] = np.cos(a)
    roll[:, 0, 1], roll[:, 1, 0] = -np.sin(a), np.sin(a)
    rotations = (camera[:, None] @ roll).transpose(0, 1, 3, 2).reshape(-1, 3, 3)
    if symmetry_tfs is not None:
        transforms = np.asarray(symmetry_tfs)
        if transforms.ndim != 3 or transforms.shape[1:] != (4, 4) or not len(transforms):
            raise ValueError("Expected a nonempty list of object-frame 4x4 symmetries")
        kept = []
        threshold = 1 + 2 * math.cos(math.radians(30))
        for rotation in rotations:
            equivalent = rotation @ transforms[:, :3, :3]
            if not kept or not (np.einsum("sij,kij->sk", equivalent, kept) > threshold).any():
                kept.append(rotation)
        rotations = np.asarray(kept)
    poses = np.tile(np.eye(4), (len(rotations), 1, 1))
    poses[:, :3, :3] = rotations
    poses[:, 2, 3] = 1  # overwritten by the measured center at registration
    return torch.from_numpy(poses.astype(np.float32))


def _neighbors(depth):
    """Yield zero-padded depth views and squared pixel offsets across a 5×5 neighborhood."""
    h, w = depth.shape
    padded = F.pad(depth, (2, 2, 2, 2))
    for u in range(5):
        for v in range(5):
            yield padded[v:v+h, u:u+w], (u-2)**2 + (v-2)**2


def filter_depth(depth):
    """The two released radius-two filters on optical-axis depth in metres."""
    depth = torch.where(depth.isfinite(), depth, 0).float()
    h, w = depth.shape
    y, x = torch.arange(h, device=depth.device), torch.arange(w, device=depth.device)
    counts = ((y + 3).clamp_max(h) - (y - 2).clamp_min(0))[:, None] * (
        (x + 3).clamp_max(w) - (x - 2).clamp_min(0))[None]
    good = torch.zeros_like(depth, dtype=torch.int16)
    for neighbor, _ in _neighbors(depth):
        good += (neighbor >= 0.001) & (neighbor < 100) & ((neighbor - depth).abs() <= 0.001)
    eroded = torch.where(5 * good >= counts, depth, 0)
    total = torch.zeros_like(depth)
    count = torch.zeros_like(good)
    for neighbor, _ in _neighbors(eroded):
        valid = (neighbor >= 0.001) & (neighbor < 100)
        total += torch.where(valid, neighbor, 0)
        count += valid
    mean = total / count.clamp_min(1)
    total.zero_()
    weight_sum = torch.zeros_like(depth)
    for neighbor, distance2 in _neighbors(eroded):
        valid = (neighbor >= 0.001) & (neighbor < 100) & ((neighbor - mean).abs() < 0.01)
        weight = torch.exp(-distance2 / 8. - (eroded - neighbor).square() / 2e10)
        weight = torch.where(valid, weight, 0)
        weight_sum += weight
        total.addcmul_(weight, neighbor)
    return total / weight_sum.clamp_min(torch.finfo(depth.dtype).tiny)


def _tensor(value, device, dtype=None):
    """Convert input to a tensor on the requested device, making NumPy arrays contiguous first."""
    if isinstance(value, np.ndarray):
        value = np.ascontiguousarray(value)
    return torch.as_tensor(value, device=device, dtype=dtype)


class FoundationPoseRuntime:
    """Stateful model-based estimator. Public poses map original CAD into camera metres."""

    def __init__(self, heads, mesh, device=None, *, chunk_size=16, amp=None, symmetry_tfs=None):
        """Prepare the pose heads, centered mesh and registration rotation grid on the inference device."""
        self.device = torch.device(device) if device is not None else next(heads.parameters()).device
        self.heads = heads.to(self.device).eval()
        self.mesh = mesh
        self._mesh = {k: v.to(self.device) if torch.is_tensor(v) else v for k, v in mesh.items()}
        self.diameter = float(mesh["diameter"])
        if not math.isfinite(self.diameter) or self.diameter <= 0:
            raise ValueError("Mesh diameter must be positive and finite, in metres")
        if type(chunk_size) is not int or chunk_size < 1:
            raise ValueError("chunk_size must be a positive integer")
        self.chunk_size = chunk_size
        self.amp = self.device.type == "cuda" if amp is None else bool(amp)
        self.rot_grid = rotation_grid(symmetry_tfs).to(self.device)
        self.pose_last = self.poses = self.scores = None

    def get_tf_to_centered_mesh(self):
        """Return the transform from the authored CAD coordinates to the centered mesh frame."""
        transform = torch.eye(4, device=self.device)
        transform[:3, 3] = -_tensor(self.mesh["center"], self.device, torch.float32)
        return transform

    def _frame(self, K, rgb, depth):
        """Prepare aligned RGB and filtered metric depth with validated camera intrinsics for inference."""
        K = _tensor(K, self.device, torch.float32)
        rgb = _tensor(rgb, self.device)
        depth = _tensor(depth, self.device, torch.float32)
        if K.shape != (3, 3) or rgb.ndim != 3 or rgb.shape[-1] != 3 or depth.shape != rgb.shape[:2]:
            raise ValueError("Expected 3x3 intrinsics and aligned HxWx3 RGB / HxW metric depth")
        if not torch.isfinite(K).all() or K[0, 0] <= 0 or K[1, 1] <= 0:
            raise ValueError("Invalid camera intrinsics")
        return {"K": K, "rgb": rgb, "depth": filter_depth(depth), "mesh": self._mesh}

    def _refine(self, item, poses, iterations):
        """Iteratively update centered-mesh poses using rendered crops and the refinement head."""
        if type(iterations) is not int or iterations < 1:
            raise ValueError("Refinement iterations must be a positive integer")
        for _ in range(iterations):
            refined = []
            for batch in poses.split(self.chunk_size):
                pairs = render_pairs(item, batch, "refiner")
                with torch.autocast(self.device.type, enabled=self.amp):
                    output = self.heads.refiner(*pairs)
                refined.append(apply_refinement(batch, output, self.diameter, math.radians(20)))
            poses = torch.cat(refined)
        return poses

    def _score(self, item, poses):
        """Extract candidate features in batches and score all poses jointly with cross-attention."""
        # Only spatial features are independent. All candidates take part in
        # the same cross-attention, including candidates in different chunks.
        features = []
        scorer = self.heads.scorer
        for batch in poses.split(self.chunk_size):
            pairs = render_pairs(item, batch, "scorer")
            with torch.autocast(self.device.type, enabled=self.amp):
                features.append(scorer.extract_feat(*pairs))
        with torch.autocast(self.device.type, enabled=self.amp):
            features = torch.cat(features)[None]
            ranked, _ = scorer.att_cross(features, features, features)
            scores = scorer.linear(ranked).flatten()
        return scores.float() + 100  # the v1 predictor's published score convention

    @torch.inference_mode()
    def register(self, K, rgb, depth, ob_mask, iteration=5):
        """Estimate the CAD-to-camera pose from a segmented RGB-D frame and initialize tracking when depth suffices."""
        item = self._frame(K, rgb, depth)
        mask = _tensor(ob_mask, self.device).bool()
        if mask.shape != item["depth"].shape:
            raise ValueError("Object mask must match the RGB-D frame")
        self.pose_last = self.poses = self.scores = None
        valid_depth = item["depth"][mask & (item["depth"] >= 0.001)]
        center = item["depth"].new_zeros(3)
        if valid_depth.numel():
            y, x = mask.nonzero(as_tuple=True)
            pixel = torch.stack(((x.amin()+x.amax()) * .5, (y.amin()+y.amax()) * .5, center.new_ones(())))
            # np.median in stock v1 averages the two central values for an even count.
            mid = len(valid_depth) // 2
            ordered = valid_depth.sort().values
            z = (ordered[mid] + ordered[(len(ordered)-1)//2]) * .5
            center = torch.linalg.solve(item["K"], pixel) * z
        if len(valid_depth) < 4:
            fallback = torch.eye(4, device=self.device)
            fallback[:3, 3] = center
            return fallback.cpu().numpy()
        poses = self.rot_grid.clone()
        poses[:, :3, 3] = center
        poses = self._refine(item, poses, iteration)
        values = self._score(item, poses)
        order = values.argsort(descending=True)
        self.poses, self.scores = poses[order], values[order]
        self.pose_last = self.poses[0]
        return (self.pose_last @ self.get_tf_to_centered_mesh()).cpu().numpy()

    @torch.inference_mode()
    def track_one(self, rgb, depth, K, iteration=3):
        """Refine the last pose against the next RGB-D frame and return the CAD-to-camera transform."""
        if self.pose_last is None:
            raise RuntimeError("Register an object successfully before tracking")
        item = self._frame(K, rgb, depth)
        self.pose_last = self._refine(item, self.pose_last.reshape(1, 4, 4), iteration)[0]
        return (self.pose_last @ self.get_tf_to_centered_mesh()).cpu().numpy()

    @torch.inference_mode()
    def score_poses(self, K, rgb, depth, poses_centered):
        """Score centered-mesh poses against an RGB-D frame in the supplied order."""
        poses = _tensor(poses_centered, self.device, torch.float32).reshape(-1, 4, 4)
        if not len(poses):
            raise ValueError("Scoring requires at least one candidate")
        return self._score(self._frame(K, rgb, depth), poses)

    @torch.inference_mode()
    def render(self, K, H, W, roi, poses_centered):
        """Return depth, camera XYZ and unit surface normals on integer image-pixel rays."""
        x0, y0, x1, y1 = map(operator.index, roi)
        size = y1-y0, x1-x0
        if min(H, W, *size) <= 0:
            raise ValueError("Expected positive sensor and ROI dimensions")
        intrinsics = _tensor(K, self.device, torch.float32).clone()
        intrinsics[0, 2] += .5-x0
        intrinsics[1, 2] += .5-y0
        poses = _tensor(poses_centered, self.device, torch.float32).reshape(-1, 4, 4)
        if not len(poses):
            raise ValueError("Rendering requires at least one candidate")
        xyz, normals = [], []
        chunk = min(self.chunk_size, max(1, 524288 // (size[0] * size[1])))
        for batch in poses.split(chunk):
            normal, points = rasterize(self._mesh, batch, intrinsics.expand(len(batch), -1, -1),
                                       size, surface_normals=True)
            normals.append(normal.permute(0, 2, 3, 1))
            xyz.append(points.permute(0, 2, 3, 1))
        points = torch.cat(xyz)
        return points[..., 2], points, torch.cat(normals)
