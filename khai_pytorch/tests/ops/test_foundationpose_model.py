# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Checkpoint-free regressions for the released RGB-D head and pose conventions."""
import math

import torch
from khai_pytorch.ops.models.foundationpose.model import (
    RefineNet,
    ScoreNetMultiPair,
    apply_refinement,
    corresponding_add,
    refiner_loss,
    scorer_loss,
)


@torch.no_grad()
def test_v1_heads_keep_pair_and_candidate_axes():
    """Check head output shapes and scorer equivariance to candidate permutations within an object."""
    rgbxyz = torch.rand(6, 6, 16, 24)
    scene = torch.rand_like(rgbxyz)
    delta = RefineNet().eval()(rgbxyz, scene)
    assert delta.keys() == {"trans", "rot"}
    assert all(x.shape == (6, 3) and x.isfinite().all() for x in delta.values())
    scorer = ScoreNetMultiPair().eval()
    scores = scorer(rgbxyz, scene, L=3)["score_logit"]
    assert scores.shape == (2, 3)
    # Each object's three candidates can be permuted independently.
    order = [2, 0, 1, 4, 5, 3]
    reordered = scorer(rgbxyz[order], scene[order], L=3)["score_logit"]
    torch.testing.assert_close(reordered, scores.flatten()[order].reshape(2, 3))


def test_refiner_camera_frame_sign_radius_and_decoder():
    """Check camera-frame rotation sign, radius-scaled translation and decoder gradients at identity."""
    scale = math.radians(20)
    angle = 0.6 * scale
    seed = torch.eye(4).repeat(2, 1, 1)
    seed[:, :3, :3] = torch.tensor([[0, -1, 0], [1, 0, 0], [0, 0, 1]])  # Object z turned 90°.
    seed[:, :3, 3] = torch.tensor([0.2, 0.3, 1.5])
    diameter = torch.tensor([1., 4.])
    target = seed.clone()
    target[:, :3, 3] += torch.tensor([.1, -.1, .2])
    c, s = math.cos(angle), math.sin(angle)
    camera_rotation = torch.tensor([[1, 0, 0], [0, c, -s], [0, s, c]])
    target[:, :3, :3] = camera_rotation @ seed[:, :3, :3]
    trans = (target[:, :3, 3] - seed[:, :3, 3]) / (diameter[:, None] / 2)
    raw_target = torch.tensor([-.6, 0., 0.]).expand(2, -1)
    loss = refiner_loss({"trans": trans, "rot": raw_target}, seed, target, diameter, scale, .1)
    torch.testing.assert_close(loss, torch.tensor(0.), atol=1e-12, rtol=0)
    wrong = refiner_loss({"trans": trans, "rot": -raw_target}, seed, target, diameter, scale, .1)
    torch.testing.assert_close(wrong, torch.tensor(.1 * 1.2**2 / 3))
    updated = apply_refinement(seed, {"trans": trans, "rot": torch.atanh(raw_target)}, diameter, scale)
    torch.testing.assert_close(updated, target)

    # At identity, the camera-frame rotation and translation must still be differentiable.
    zero = {"trans": torch.zeros(1, 3, requires_grad=True), "rot": torch.zeros(1, 3, requires_grad=True)}
    pose = apply_refinement(torch.eye(4)[None], zero, 4.0, scale)
    (pose[0, 1, 2] + pose[0, 2, 3]).backward()
    torch.testing.assert_close(zero["trans"].grad, torch.tensor([[0., 0., 2.]]))
    torch.testing.assert_close(zero["rot"].grad, torch.tensor([[scale, 0., 0.]]))


def test_archived_fp32_refiner_targets():
    """Check a released-method target for which equivalent FP32 formulas round differently."""
    seed = torch.eye(4)[None]
    target = seed.clone()
    target[0, :3, :3] = torch.tensor([
        [0.98382854, -0.11097649, -0.14059035],
        [0.08709246, 0.98228604, -0.16591890],
        [0.15651305, 0.15099140, 0.97606623],
    ])
    target[0, 0, 3] = 0.031
    # Recorded from the archived radius scaling and PyTorch3D so3_log_map in FP32.
    output = {
        "trans": torch.tensor([[0.1878787875, 0, 0]]),
        "rot": torch.tensor([[-0.4583662450, 0.4297183752, -0.2864789069]]),
    }
    loss = refiner_loss(output, seed, target, 0.33, math.radians(20), 0.1)
    # One FP32 rounding step in a rotation component contributes 2.96e-17 to
    # this loss. The legacy translation calculation alone contributes 7.40e-17.
    torch.testing.assert_close(loss, torch.tensor(0.), atol=3e-17, rtol=0)


def test_add_order_gate_and_ranking_gradients():
    """Check that ADD ordering and the angle gate select the pairs contributing ranking gradients."""
    gt = torch.eye(4)
    poses = gt.repeat(3, 1, 1)
    quarter_turn = torch.tensor([[0., -1., 0.], [1., 0., 0.], [0., 0., 1.]])
    poses[[1, 2], :3, :3] = quarter_turn
    poses[:, 0, 3] = torch.tensor([.03, 0., .04])
    # On-axis vertices keep candidate 1 geometrically exact despite its 90° rotation.
    vertices = torch.tensor([[0., 0., .05], [0., 0., -.05]])
    errors = corresponding_add(poses, gt, vertices)
    torch.testing.assert_close(errors, torch.tensor([.03, 0., .04]))
    logits = torch.tensor([[.2, .7, .3]], requires_grad=True)
    loss, count = scorer_loss(logits, errors, poses, gt, margin=.1, positive_angle_deg=10)
    assert count == 1  # Only the pair 0 (better) vs 2 remains.
    torch.testing.assert_close(loss, torch.tensor(.2))
    loss.backward()
    torch.testing.assert_close(logits.grad, torch.tensor([[-1., 0., 1.]]))

    poses[:, :3, :3] = quarter_turn
    logits.grad = None
    loss, count = scorer_loss(logits, errors, poses, gt, margin=.1, positive_angle_deg=10)
    assert count == 0 and loss == 0
    loss.backward()
    torch.testing.assert_close(logits.grad, torch.zeros_like(logits))


def test_add_ties_are_unordered_and_gradients_follow_the_candidates():
    """Check tie handling and ranking gradients when candidates with nearly equal ADD are reordered."""
    gt = torch.eye(4)
    poses = gt.repeat(3, 1, 1)
    error = torch.tensor(.03)
    # Even the next representable larger ADD supplies a strict preference.
    errors = torch.stack((error, error, torch.nextafter(error, torch.tensor(1.))))
    for order in ([0, 1, 2], [2, 1, 0]):
        logits = torch.tensor([[.10, .12, .08]], requires_grad=True)
        loss, count = scorer_loss(logits[:, order], errors[order], poses[order], gt,
                                  margin=.1, positive_angle_deg=10)
        assert count == 2
        torch.testing.assert_close(loss, torch.tensor(.07))
        loss.backward()
        torch.testing.assert_close(logits.grad, torch.tensor([[-.5, -.5, 1.]]))

    logits = torch.tensor([[.10, .12, .08]], requires_grad=True)
    loss, count = scorer_loss(logits, error.expand(3), poses, gt, margin=.1, positive_angle_deg=10)
    assert count == 0 and loss == 0
    loss.backward()
    torch.testing.assert_close(logits.grad, torch.zeros_like(logits))
