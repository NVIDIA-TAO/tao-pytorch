# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Triangle z-buffer and differentiable interpolation for an OpenCV camera."""
from functools import lru_cache
from importlib import import_module

import numpy as np
import torch
from torch.nn import functional as F


@lru_cache(maxsize=8)
def _cuda_rasterizer(device):
    """Create a cached CUDA context when the optional nvdiffrast backend is available."""
    try:
        dr = import_module("nvdiffrast.torch")
    except ImportError:
        return None
    return dr, dr.RasterizeCudaContext(device=device)


def _software_faces(homogeneous, faces, size):
    """Tiled z-buffer on CPU; vary triangle count independently of polygon screen area."""
    # Each vertex holds (x*z, y*z, z) in crop coordinates. The inverse of a
    # triangle's three column vectors maps a pixel ray to barycentrics / depth.
    tri = homogeneous[faces].astype(np.float64)
    # Depth testing uses the unsnapped triangle plane, including samples
    # admitted at a rounded silhouette edge.
    plane = np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0])
    plane_d = (tri[:, 0] * plane).sum(-1)
    inv_depth = plane / np.where(np.abs(plane_d) > 1e-15, plane_d, 1)[:, None]
    zx = tri[:, :, 2]
    projected = tri[:, :, :2] / np.where(np.abs(zx) > 1e-12, zx, 1e-12)[:, :, None]
    crosses_camera = zx.min(1) <= 0
    # The CUDA rasterizer uses four fractional bits for triangle coverage.
    # Snap visibility edges only; the positions and attributes returned to the
    # networks still use the original floating-point vertices.
    in_front = ~crosses_camera
    projected[in_front] = np.rint(projected[in_front] * 16) / 16
    tri[in_front, :, :2] = projected[in_front] * zx[in_front, :, None]
    a, b, c = tri[:, 0], tri[:, 1], tri[:, 2]
    cof = np.stack((np.cross(b, c), np.cross(c, a), np.cross(a, b)), axis=1)
    det = (a * cof[:, 0]).sum(-1)
    keep = (np.abs(det) > 1e-15) & (np.abs(plane_d) > 1e-15) & (zx.max(1) >= 0.001) & (zx.min(1) <= 100)
    inv = cof / np.where(keep, det, 1)[:, None, None]
    # Give a sample exactly on a shared edge to just one of its triangles.
    edges = (projected[:, [2, 0, 1]] - projected[:, [1, 2, 0]]) * np.sign(det)[:, None, None]
    # Native rendering flips an OpenGL image after rasterization, so in the
    # returned image the inclusive horizontal edge is the bottom edge.
    included = (edges[:, :, 1] < 0) | ((edges[:, :, 1] == 0) & (edges[:, :, 0] < 0))
    thresholds = np.where(included | crosses_camera[:, None], -1e-10, 1e-10)
    lower, upper = projected.min(1), projected.max(1)
    lower[crosses_camera], upper[crosses_camera] = -np.inf, np.inf
    out_h, out_w = size
    output = np.full(size, -1, np.int64)
    tile = 8
    for top in range(0, out_h, tile):
        height = min(tile, out_h - top)
        y_hits = keep & (lower[:, 1] <= top + height - 0.5) & (upper[:, 1] >= top + 0.5)
        for left in range(0, out_w, tile):
            width = min(tile, out_w - left)
            active = np.flatnonzero(y_hits & (lower[:, 0] <= left + width - 0.5)
                                    & (upper[:, 0] >= left + 0.5))
            if not len(active):
                continue
            yy, xx = np.mgrid[top:top + height, left:left + width]
            rays = np.stack((xx.ravel() + 0.5, yy.ravel() + 0.5, np.ones(xx.size)))
            pixels = np.arange(xx.size)
            best_inv_z = np.zeros(xx.size)
            winner = np.full(xx.size, -1, np.int64)
            for start in range(0, len(active), 512):
                ids = active[start:start + 512]
                reciprocal_weights = inv[ids] @ rays
                inv_z = inv_depth[ids] @ rays
                valid = ((reciprocal_weights >= thresholds[ids, :, None]).all(axis=1)
                         & (inv_z >= 0.01) & (inv_z <= 1000))
                visible = np.where(valid, inv_z, 0)
                j = visible.argmax(axis=0)
                depth = visible[j, pixels]
                closer = depth > best_inv_z
                best_inv_z[closer] = depth[closer]
                winner[closer] = ids[j[closer]]
            output[top:top + height, left:left + width] = winner.reshape(height, width)
    return torch.from_numpy(output)


@torch.no_grad()
def _visible_faces(projected, faces, size):
    """Visibility is discrete; all subsequent triangle intersections stay in autograd."""
    if isinstance(size, (int, np.integer)):
        size = (int(size), int(size))
    native = _cuda_rasterizer(projected.device) if projected.is_cuda else None
    if native is not None:
        dr, ctx = native
        z = projected[..., 2]
        near, far = 0.001, 100.0
        height, width = size
        clip = torch.stack((projected[..., 0] * (2 / width) - z,
                            z - projected[..., 1] * (2 / height),
                            z * ((far + near) / (far - near)) - 2 * far * near / (far - near),
                            z), dim=-1)
        rast, _ = dr.rasterize(ctx, clip.contiguous(), faces.int().contiguous(), size)
        return rast[..., 3].flip(1).long() - 1
    face_array = faces.cpu().numpy()
    hits = [_software_faces(view, face_array, size) for view in projected.detach().cpu().numpy()]
    return torch.stack(hits).to(projected.device)


def _texture_lookup(tex, uv):
    """Linear interpolation with repeat boundary conditions, BOP UV origin bottom left."""
    h, w = tex.shape[:2]
    uv = torch.stack((uv[:, 0], 1 - uv[:, 1]), dim=1)
    xy = uv * uv.new_tensor((w, h)) - 0.5
    ij = xy.floor().long()
    dx, dy = (xy - ij).unbind(1)
    i, j = ij.unbind(1)
    top = torch.lerp(tex[j % h, i % w].float(), tex[j % h, (i + 1) % w].float(), dx[:, None])
    bot = torch.lerp(tex[(j + 1) % h, i % w].float(), tex[(j + 1) % h, (i + 1) % w].float(), dx[:, None])
    return torch.lerp(top, bot, dy[:, None]) / 255


def rasterize(mesh, poses, camera_to_crop, size, *, surface_normals=False):
    """Return two NCHW tensors: lit RGB (or unit camera normals), and camera XYZ in metres."""
    height, width = (size, size) if isinstance(size, int) else size
    device = poses.device
    vertices = mesh["vertices"].to(device)
    faces = mesh["faces"].to(device)
    rotation = poses[:, :3, :3]
    camera = vertices @ rotation.transpose(1, 2) + poses[:, None, :3, 3]
    projected = camera @ camera_to_crop.transpose(1, 2)
    hit = _visible_faces(projected, faces, (height, width))
    view, y, x = (hit >= 0).nonzero(as_tuple=True)
    flat = poses.new_zeros((len(poses) * height * width, 6))
    if view.numel():
        ti = hit[view, y, x]
        corners = faces[ti]
        a, b, c = camera[view[:, None], corners].unbind(1)
        pixels = torch.stack((x + 0.5, y + 0.5, torch.ones_like(x)), dim=1).float()
        rays = (camera_to_crop.inverse()[view] @ pixels[:, :, None]).squeeze(-1)
        # Möller–Trumbore on the selected face. Recompute continuous weights
        # here so joint scorer loss can propagate into the refined pose.
        e1, e2 = b - a, c - a
        h = torch.linalg.cross(rays, e2)
        determinant = (e1 * h).sum(1)
        q = torch.linalg.cross(-a, e1)
        u = (-a * h).sum(1) / determinant
        v = (rays * q).sum(1) / determinant
        xyz = rays * ((e2 * q).sum(1) / determinant)[:, None]
        weights = torch.stack((1 - u - v, u, v), dim=1)
        camera_normals = mesh["normals"].to(device) @ rotation.transpose(1, 2)
        if surface_normals:
            normals = camera_normals[view[:, None], corners]
            attribute = F.normalize((normals * weights[:, :, None]).sum(1), dim=-1)
        else:
            if "texture" in mesh:
                uv = (mesh["face_uv"].to(device)[ti] * weights[:, :, None]).sum(1)
                rgb = _texture_lookup(mesh["texture"].to(device), uv)
            else:
                rgb = (mesh["colors"].to(device)[corners] * weights[:, :, None]).sum(1)
            intensity = (-F.normalize(camera_normals, dim=-1)[view[:, None], corners, 2]).clamp(0, 1)
            attribute = (rgb * (0.8 + 0.5 * (intensity * weights).sum(1, keepdim=True))).clamp(0, 1)
        flat = flat.index_copy(0, (view * height + y) * width + x, torch.cat((attribute, xyz), dim=1))
    images = flat.reshape(len(poses), height, width, 6).permute(0, 3, 1, 2)
    return images[:, :3], images[:, 3:]
