# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Pixel grids and zero-padded sampling for FoundationPose observations."""
import torch
from torch.nn import functional as F


def _pixel_grid(h, w, device):
    """Return an H-by-W grid of homogeneous pixel coordinates (x, y, 1)."""
    y, x = torch.meshgrid(torch.arange(h, device=device, dtype=torch.float32),
                          torch.arange(w, device=device, dtype=torch.float32), indexing="ij")
    return torch.stack((x, y, torch.ones_like(x)), dim=-1)


def _warp(image, source_to_destination, size, mode, *, training=False):
    """Sample with the release grid convention. Training reproduces the archive's row-wise transform."""
    def normalized(h, w):
        """Map pixel coordinates to the normalized grid using the image corners."""
        minimum = 1e-14 if training else 1
        matrix = image.new_tensor([[2 / max(w - 1, minimum), 0, -1], [0, 2 / max(h - 1, minimum), -1], [0, 0, 1]])
        # Keep the singleton batch to use the archive's batched matrix product at pixel boundaries.
        return matrix.unsqueeze(0) if training else matrix

    src = normalized(*image.shape[-2:])
    dst = normalized(*size)
    inverse = (dst @ (source_to_destination @ src.inverse())).inverse()
    h, w = size
    pixels = _pixel_grid(h, w, image.device)
    minimum = 0 if training else 1
    pixels[:, :, 0] = (pixels[:, :, 0] / max(w - 1, minimum) - 0.5) * 2
    pixels[:, :, 1] = (pixels[:, :, 1] / max(h - 1, minimum) - 0.5) * 2
    if training:
        # The archive multiplies one image row per batch matrix. Operation order
        # determines which source pixel wins an exact nearest-neighbour tie.
        rows = pixels.expand(len(inverse), -1, -1, -1).reshape(-1, w, 3)
        coords = torch.bmm(rows, inverse.repeat_interleave(h, dim=0).transpose(1, 2))
        z = coords[..., 2:]
        scale = torch.where(z.abs() > 1e-8, 1 / (z + 1e-8), 1.)
        grid = (coords[..., :2] * scale).reshape(-1, h, w, 2)
    else:
        coords = pixels.reshape(-1, 3) @ inverse.transpose(1, 2)
        grid = (coords[..., :2] / coords[..., 2:]).reshape(-1, h, w, 2)
    return F.grid_sample(image.expand(len(grid), -1, -1, -1), grid,
                         mode=mode, padding_mode="zeros", align_corners=False)
