# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Released refiner objective and the multi-candidate joint-training ranking objective."""
import math

import torch

from khai_pytorch.ops.models.foundationpose.model.geometry import (
    _pose_like,
    _radius,
    _rotation_vector,
)


def refiner_loss(output, seed, target, diameter, rot_normalizer, rotation_weight, *, legacy_targets=False):
    """Mean translation-component MSE plus weighted raw rotation-component MSE.

    Seed and target use the same centered mesh frame and metric translation.
    A single target per object broadcasts over the candidate axis of [B,L,4,4].
    """
    with torch.autocast(seed.device.type, enabled=False):
        with torch.no_grad():
            seed = seed.float()
            target = _pose_like(target, seed)
            translation = target[..., :3, 3] - seed[..., :3, 3]
            radius = _radius(diameter, seed)
            # Preserve the original floating-point operation order for each checkpoint recipe.
            if legacy_targets:
                delta_t = translation / radius
                rotation = seed[..., :3, :3] @ target[..., :3, :3].transpose(-1, -2)
            else:
                delta_t = translation * radius.reciprocal()
                rotation = (target[..., :3, :3] @ seed[..., :3, :3].transpose(-1, -2)).transpose(-1, -2)
            delta_r = _rotation_vector(rotation, legacy=legacy_targets)
            delta_r = delta_r / rot_normalizer
        # The training target is on the raw rotation output. tanh belongs to
        # the inference decoder and the refined poses passed into the scorer.
        translation = output["trans"].float().reshape_as(delta_t)
        rotation = output["rot"].float().reshape_as(delta_r)
        return (translation - delta_t).square().mean() + rotation_weight * (rotation - delta_r).square().mean()


def scorer_loss(logits, add_errors, poses, target, margin, positive_angle_deg):
    """Return (mean hinge loss, eligible-pair count) for an object-grouped score matrix.

    A pair contributes when one candidate has strictly lower ADD and clears
    the rotation gate. Satisfied margins count in the mean. Labels and pose
    errors are detached; gradients flow through the logits and their inputs.
    """
    if logits.ndim != 2 or logits.shape[1] < 2:
        raise ValueError("Ranking requires [B,L] logits with at least two candidates per object")
    batch_size, count = logits.shape
    with torch.autocast(logits.device.type, enabled=False):
        with torch.no_grad():
            poses = poses.detach().float().reshape(batch_size, count, 4, 4)
            if target.shape == (batch_size * count, 4, 4):
                target = target.reshape_as(poses)
            target = _pose_like(target, poses)
            relative = poses[..., :3, :3] @ target[..., :3, :3].transpose(-1, -2)
            cosine = (relative.diagonal(dim1=-2, dim2=-1).sum(-1) - 1) * 0.5
            ranked_add, order = add_errors.detach().reshape_as(logits).sort(dim=-1)
            angle = cosine.clamp(-1, 1).acos().gather(1, order)
            better, worse = torch.triu_indices(count, count, offset=1, device=logits.device)
            eligible = ((ranked_add[:, better] < ranked_add[:, worse])
                        & (angle[:, better] <= math.radians(positive_angle_deg)))
            weight = eligible.sum()
        ranked = logits.float().gather(1, order)
        violations = (ranked[:, worse] - ranked[:, better] + margin).clamp_min(0)
        loss = violations.masked_fill(~eligible, 0).sum() / weight.clamp_min(1)
        return loss, weight
