# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Reconstruct the archived FoundationPose training observation from a calibrated RGB-D frame."""

import numpy as np
import torch

from khai_pytorch.ops.models.foundationpose.dataloader.sampling import _warp


def _sample(image, x, y):
    """Gather integer sensor pixels, padding out-of-frame locations with zero."""
    height, width = image.shape[:2]
    valid = (x >= 0) & (x < width) & (y >= 0) & (y < height)
    values = image[y.clip(0, height - 1), x.clip(0, width - 1)]
    return np.where(valid[..., None] if image.ndim == 3 else valid, values, 0)


def _crop_rgb_depth(rgb, depth, affine, size):
    """Apply OpenCV's 10-bit affine mapping, 5-bit RGB interpolation and nearest depth sampling."""
    (a, b, tx), (c, d, ty) = affine.astype(np.float64)
    det = a * d - b * c
    inverse = np.array([[d, -b], [-c, a]]) * (1. / det if det else 0.)
    offset = -inverse[:, 0] * tx - inverse[:, 1] * ty
    axis = np.arange(size)
    # OpenCV rounds the column terms and row origins separately before summing them.
    columns = np.rint(inverse[:, 0, None] * axis * 1024).astype(np.int64)
    rows = np.rint((inverse[:, 1, None] * axis + offset[:, None]) * 1024).astype(np.int64)
    if b == c == 0:
        # Pose windows are axis-aligned, so broadcast their independent sensor coordinates.
        x, y = columns[0, None, :] + rows[0, 0], rows[1, :, None]
    else:
        x, y = columns[:, None, :] + rows[:, :, None]
    cropped_depth = _sample(depth, (x + 512) >> 10, (y + 512) >> 10)

    x, y = (x + 16) >> 5, (y + 16) >> 5
    fx, fy = (x % 32).astype(np.int32)[..., None], (y % 32).astype(np.int32)[..., None]
    x, y = x >> 5, y >> 5
    top = _sample(rgb, x, y) * (32 - fx) + _sample(rgb, x + 1, y) * fx
    bottom = _sample(rgb, x, y + 1) * (32 - fx) + _sample(rgb, x + 1, y + 1) * fx
    color = ((top * (32 - fy) + bottom * fy + 512) >> 10).astype(np.uint8)
    return color, cropped_depth


def crop_observation(rgb, depth, K, transform, size):
    """Crop RGB and Z like the archive reader, then backproject the crop on the original camera grid."""
    affines = transform.detach().cpu().numpy()[:, :2]
    images, depths = zip(*(_crop_rgb_depth(rgb, depth, affine, size) for affine in affines))
    color = torch.from_numpy(np.stack(images)).to(K.device).permute(0, 3, 1, 2).float() / 255
    cropped_z = torch.from_numpy(np.stack(depths)).to(K.device)[:, None]

    # The archive reconstructs XYZ from the stored depth crop, including its missing pixels and padding.
    z = _warp(cropped_z, transform.inverse(), depth.shape, "nearest", training=True)[:, 0]
    height, width = depth.shape
    u = torch.arange(width, device=K.device, dtype=z.dtype)
    v = torch.arange(height, device=K.device, dtype=z.dtype)[:, None]
    x = (u - K[0, 2]) * z / K[0, 0]
    y = (v - K[1, 2]) * z / K[1, 1]
    xyz = torch.stack((x, y, z), dim=1).masked_fill(z[:, None] < 0.001, 0)
    return color, _warp(xyz, transform, (size, size), "nearest", training=True)
