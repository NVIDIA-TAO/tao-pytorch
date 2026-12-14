# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Exact fixed-point crop and optional cross-checks against the FoundationPose archive's libraries."""
import numpy as np
import pytest
import torch
from khai_pytorch.ops.models.foundationpose.dataloader.training_crop import (
    _crop_rgb_depth,
    crop_observation,
)


def test_affine_half_pixels_and_zero_padding():
    """Check half-up RGB and nearest-depth rounding on both edges without an external oracle."""
    depth = np.array([[1, 2], [3, 4]], dtype=np.float32)
    rgb = np.repeat(np.array([[9, 50], [81, 200]], dtype=np.uint8)[..., None], 3, axis=2)
    affine = np.array([[1, 0, 0.5], [0, 1, 0.5]])
    color, cropped_depth = _crop_rgb_depth(rgb, depth, affine, 3)
    np.testing.assert_array_equal(cropped_depth, [[1, 2, 0], [3, 4, 0], [0, 0, 0]])
    expected = np.array([[2, 15, 13], [23, 85, 63], [20, 70, 50]])
    np.testing.assert_array_equal(color, np.repeat(expected[..., None], 3, axis=2))


@pytest.mark.parametrize("height,width,size", [(5, 7, 5), (19, 27, 32), (96, 128, 160)])
def test_archive_sampling_references(height, width, size):
    """Compare entire RGB, depth and camera-XYZ crops on pixel ties, rotation, shear, and padding."""
    cv2 = pytest.importorskip("cv2")
    kornia = pytest.importorskip("kornia")
    if not kornia.__version__.startswith("0.7."):
        pytest.skip("The archived Kornia 0.7 warp defines the reference at nearest-neighbour ties")
    warp = kornia.geometry.transform.warp_perspective
    rng = np.random.default_rng(7)
    rgb = rng.integers(0, 256, (height, width, 3), dtype=np.uint8)
    depth = rng.uniform(0.002, 1, (height, width)).astype(np.float32)
    depth[::3, ::5] = 0
    depth[0, 0] = 0.5
    transforms = np.tile(np.eye(3, dtype=np.float32), (12, 1, 1))
    transforms[0, :2] = [[1.3, 0, -2.7], [0, 1.2, 1.1]]
    transforms[1, :2, 2] = [0.5, -0.5]
    transforms[2, :2, 2] = [1. / 64, 3. / 64]
    transforms[3:, :2, :2] += rng.uniform(-0.4, 0.4, (9, 2, 2))
    transforms[3:, :2, 2] = rng.uniform(-6, 6, (9, 2))
    # At 19x27, one intermediate rounding decides whether output (4, 0) sees sensor pixel (0, 0).
    transforms[4, :2] = [[1.0245120525, -0.5159537792, 4], [0.4595184326, -1.3864988089, 0]]
    images, depths = [], []
    for affine in transforms[:, :2]:
        image = cv2.warpAffine(rgb, affine, (size, size))
        z = cv2.warpAffine(depth, affine, (size, size), flags=cv2.INTER_NEAREST)
        sample_rgb, sample_z = _crop_rgb_depth(rgb, depth, affine, size)
        np.testing.assert_array_equal(sample_rgb, image)
        np.testing.assert_array_equal(sample_z, z)
        images.append(image)
        depths.append(z)

    K = torch.tensor([[width * 1.2, 0, width / 2], [0, height * 1.1, height / 2], [0, 0, 1.]])
    tf = torch.from_numpy(transforms)
    color, xyz = crop_observation(rgb, depth, K, tf, size)
    torch.testing.assert_close(color, torch.from_numpy(np.stack(images)).permute(0, 3, 1, 2) / 255, rtol=0, atol=0)
    z = warp(torch.from_numpy(np.stack(depths))[:, None], tf.inverse(), (height, width), mode="nearest",
             align_corners=False)[:, 0]
    u = torch.arange(width) - K[0, 2]
    v = torch.arange(height)[:, None] - K[1, 2]
    camera = torch.stack((u * z / K[0, 0], v * z / K[1, 1], z), 1)
    expected = warp(camera, tf, (size, size), mode="nearest", align_corners=False)
    torch.testing.assert_close(xyz, expected, rtol=0, atol=0)
