# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""FoundationPose v1 camera-frame updates and corresponding-vertex ADD in metres."""
import torch


def _radius(diameter, poses):
    """Accept a scalar, per-object or per-candidate diameter."""
    value = torch.as_tensor(diameter, device=poses.device, dtype=torch.float32)
    if value.shape == (*poses.shape[:-2], 1):
        value = value.squeeze(-1)
    while value.ndim < poses.ndim - 2:
        value = value.unsqueeze(-1)
    return value[..., None] * 0.5


def _pose_like(target, poses):
    """Add singleton candidate dimensions and cast targets to float32 on the pose device."""
    while target.ndim < poses.ndim:
        target = target.unsqueeze(-3)
    return target.to(device=poses.device, dtype=torch.float32)


def _rotation_matrix(vector):
    """Rodrigues' formula with its differentiable analytic limit at zero."""
    x, y, z = vector.unbind(dim=-1)
    zero = torch.zeros_like(x)
    skew = torch.stack((zero, -z, y, z, zero, -x, -y, x, zero), dim=-1).reshape(*vector.shape[:-1], 3, 3)
    angle = vector.norm(dim=-1)[..., None, None]
    identity = torch.eye(3, device=vector.device, dtype=vector.dtype)
    linear = torch.sinc(angle / torch.pi)
    quadratic = 0.5 * torch.sinc(angle / (2 * torch.pi)).square()
    return identity + linear * skew + quadratic * (skew @ skew)


def _rotation_vector(rotation, *, legacy=False):
    """Principal SO(3) logarithm, including half-turns whose skew part vanishes."""
    # Each row is 4 * q[i] * q, for the same unit quaternion (w,x,y,z).
    # Choosing the largest diagonal keeps the conversion well-conditioned.
    m00, m01, m02 = rotation[..., 0, :].unbind(-1)
    m10, m11, m12 = rotation[..., 1, :].unbind(-1)
    m20, m21, m22 = rotation[..., 2, :].unbind(-1)
    w = 1 + m00 + m11 + m22
    x = 1 + m00 - m11 - m22
    y = 1 - m00 + m11 - m22
    z = 1 - m00 - m11 + m22
    rows = torch.stack((
        torch.stack((w, m21 - m12, m02 - m20, m10 - m01), -1),
        torch.stack((m21 - m12, x, m10 + m01, m02 + m20), -1),
        torch.stack((m02 - m20, m10 + m01, y, m21 + m12), -1),
        torch.stack((m10 - m01, m02 + m20, m21 + m12, z), -1),
    ), dim=-2)
    diagonal = rows.diagonal(dim1=-2, dim2=-1)
    magnitudes = diagonal if legacy else diagonal.clamp_min(0).sqrt()
    index = magnitudes.argmax(dim=-1, keepdim=True)
    quaternion = rows.gather(-2, index[..., None].expand(*index.shape, 4)).squeeze(-2)
    if legacy:
        quaternion = torch.nn.functional.normalize(quaternion, dim=-1)
    else:
        # Match the PyTorch3D conversion used for the archive's FP32 training labels.
        # A unit-length normalization is mathematically equivalent but changes Adam's first update.
        magnitude = magnitudes.gather(-1, index)
        quaternion = quaternion.scatter(-1, index, magnitude.square()) / (2 * magnitude.clamp_min(0.1))
    quaternion = torch.where(quaternion[..., :1] < 0, -quaternion, quaternion)
    vector = quaternion[..., 1:]
    half_angle = torch.atan2(vector.norm(dim=-1, keepdim=True), quaternion[..., :1])
    return vector / (0.5 * torch.sinc(half_angle / torch.pi))


def apply_refinement(seed, output, diameter, rot_normalizer):
    """Decode raw N-by-3 head outputs to object-to-camera poses with the shape of seed.

    Seed may be [N,4,4] or [B,L,4,4]. Translation is scaled by mesh radius in
    metres. The transposed rotation update acts in the camera frame; it leaves
    the object's center fixed. Both output heads retain their gradient path.
    """
    with torch.autocast(seed.device.type, enabled=False):
        seed = seed.float()
        shape = (*seed.shape[:-2], 3)
        translation = output["trans"].float().reshape(shape) * _radius(diameter, seed)
        vector = output["rot"].float().reshape(shape).tanh() * rot_normalizer
        rotation = _rotation_matrix(-vector) @ seed[..., :3, :3]
        position = seed[..., :3, 3] + translation
        return torch.cat((torch.cat((rotation, position[..., None]), dim=-1), seed[..., 3:4, :]), dim=-2)


@torch.no_grad()
def corresponding_add(poses, target, vertices):
    """Mean labelled-vertex distance per candidate. Accept one mesh or one mesh per object.

    Poses [N,4,4] or [B,L,4,4] and target are in the same centered mesh frame.
    For ragged meshes, call once per object with its own [V,3] vertices.
    """
    if vertices.shape[-2] == 0 or vertices.shape[-1] != 3:
        raise ValueError("Expected at least one XYZ mesh vertex")
    with torch.autocast(poses.device.type, enabled=False):
        delta = poses.float() - _pose_like(target, poses)
        vertices = vertices.to(device=poses.device, dtype=torch.float32)
        while vertices.ndim < poses.ndim:
            vertices = vertices.unsqueeze(-3)
        total = torch.zeros_like(delta[..., 0, 0])
        for points in vertices.split(32768, dim=-2):
            offset = points @ delta[..., :3, :3].transpose(-1, -2) + delta[..., None, :3, 3]
            total += offset.norm(dim=-1).sum(dim=-1)
        return total / vertices.shape[-2]
