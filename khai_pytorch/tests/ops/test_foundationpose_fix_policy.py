# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Check the sensor evidence and symmetry policy with an analytic, off-center CAD."""
import subprocess
import sys
from textwrap import dedent

import numpy as np
import pytest
import torch
from khai_pytorch.ops.models.foundationpose.inference import (
    FixConfig,
    FixedFoundationPose,
    SymmetryCard,
    SymmetryGroup,
    vote_static,
)
from khai_pytorch.ops.models.foundationpose.inference.autosym import SymmetryLearner
from khai_pytorch.ops.models.foundationpose.inference.geometry import focused_evidence
from khai_pytorch.ops.models.foundationpose.inference.symcard import (
    color_samples,
    mesh_diameter,
)


def test_mesh_diameter_includes_extreme_vertices_on_a_flat_mesh():
    """Vertex 3999 was skipped by the previous 4,000-vertex sampling cap."""
    vertices = np.zeros((4001, 3))
    vertices[:, 0] = np.linspace(-1., 1., len(vertices))
    vertices[900, 1] = 1.
    vertices[3999, 0] = 20.
    assert mesh_diameter(vertices) == 21.


def test_symmetry_helpers_import_without_the_inference_runtime():
    """Declared symmetries require only NumPy, and CAD analysis adds only SciPy."""
    code = dedent("""
        import sys
        sys.modules["torch"] = sys.modules["scipy"] = None
        from khai_pytorch.ops.models.foundationpose.inference import PoseResult, SymmetryGroup, vote_static
        from khai_pytorch.ops.models.foundationpose.inference.geometry import roi_from_mask
        assert SymmetryGroup.none().label == "none"
        del sys.modules["scipy"]
        from khai_pytorch.ops.models.foundationpose.inference import SymmetryCard, build_card
        from khai_pytorch.ops.models.foundationpose.inference.autosym import SelfMap
    """)
    subprocess.run([sys.executable, "-c", code], check=True)


def test_static_vote_averages_on_one_off_center_symmetry_branch():
    """Average symmetry-equivalent poses on a common branch and exclude the outlier."""
    group = SymmetryGroup.cyclic([0, 0, 1], 2, [0.1, 0, 0])
    pose = np.eye(4)
    pose[2, 3] = 1.
    other_branch = pose @ group.discrete[1]
    other_branch[2, 3] += .002
    outlier = pose.copy()
    outlier[0, 3] += .08
    points = np.array([[0., 0., 0.], [.2, 0., 0.], [.1, .08, 0.]])
    mean, vote = vote_static([pose, other_branch, outlier], group, points, .22, .005)
    assert vote["members"] == [0, 1]
    assert vote["support_fraction"] == pytest.approx(2 / 3)
    np.testing.assert_allclose(mean[:3, :3], pose[:3, :3], atol=1e-12)
    np.testing.assert_allclose(mean[:3, 3], [0., 0., 1.001], atol=1e-12)


class PlaneBackend:
    """View a metric rectangle and render its exact ray intersections."""

    def __init__(self, offsets):
        """Set up a calibrated rectangle and candidate poses at the specified depth offsets."""
        self.device = torch.device("cpu")
        self.K = np.array([[175., 0., 40.], [0., 175., 32.], [0., 0., 1.]])
        self.true = np.eye(4)
        self.true[2, 3] = 0.5
        self.mesh = {
            "vertices": torch.tensor([[-0.06, -0.04, 0.0], [0.06, -0.04, 0.0], [0.06, 0.04, 0.0], [-0.06, 0.04, 0.0]]),
            "center": torch.tensor([0.018, -0.004, 0.007]),
            "diameter": np.hypot(0.12, 0.08),
            "faces": torch.tensor([[0, 2, 1], [0, 3, 2]]),
        }
        self.centered_from_original = np.eye(4)
        self.centered_from_original[:3, 3] = -self.mesh["center"].numpy()
        self.proposals = np.repeat(self.true[None], len(offsets), axis=0)
        self.proposals[:, 2, 3] += offsets
        self.next_track = self.true.copy()
        self.pose_last = None
        self.render_calls = 0

    def frame(self):
        """Return camera intrinsics, blank RGB, true depth and the rectangle's mask."""
        depth = self.render(self.K, 64, 80, (0, 0, 80, 64), self.true[None])[0][0].numpy()
        return self.K, np.zeros((*depth.shape, 3), dtype=np.uint8), depth, depth > 0

    def render(self, K, H, W, roi, poses_centered):
        """Intersect crop rays with each posed rectangle to obtain depth, XYZ and normals."""
        self.render_calls += 1
        x0, y0, x1, y1 = roi
        y, x = torch.meshgrid(torch.arange(y0, y1), torch.arange(x0, x1), indexing="ij")
        rays = torch.stack(((x - K[0, 2]) / K[0, 0], (y - K[1, 2]) / K[1, 1], torch.ones_like(x)), -1)
        T = torch.as_tensor(poses_centered, dtype=torch.float32)
        n = -T[:, :3, 2]
        t = T[:, :3, 3]
        z = (t * n).sum(-1)[:, None, None] / torch.einsum("hwj,bj->bhw", rays, n)
        xyz = z[..., None] * rays
        local = torch.einsum("bhwj,bjk->bhwk", xyz - t[:, None, None], T[:, :3, :3])
        visible = (local[..., 0].abs() <= .06) & (local[..., 1].abs() <= .04)
        return z * visible, xyz * visible[..., None], n[:, None, None] * visible[..., None]

    def register(self, K, rgb, depth, ob_mask, iteration):
        """Rank the preset poses and retain the first one when the mask has enough measured depth."""
        self.poses = torch.tensor(self.proposals, dtype=torch.float32)
        self.scores = torch.arange(len(self.poses), 0, -1)
        if np.count_nonzero(depth[ob_mask]) >= 4:
            self.pose_last = self.poses[0].clone()
        return self.proposals[0] @ self.centered_from_original

    def track_one(self, rgb, depth, K, iteration):
        """Store the preset centered tracking pose and return it in original mesh coordinates."""
        self.pose_last = torch.tensor(self.next_track, dtype=torch.float32)
        return self.next_track @ self.centered_from_original


def test_metric_refines_the_z_offset_and_commits_centered_state():
    """Check that depth evidence corrects a 12 mm offset and updates the backend pose."""
    backend = PlaneBackend([.012])
    fixed = FixedFoundationPose(backend)
    result = fixed.register(*backend.frame())
    assert result.status == "ok" and result.accept
    assert abs(result.pose[2, 3] - (backend.true @ backend.centered_from_original)[2, 3]) < .001
    assert result.pose_v1[2, 3] - result.pose[2, 3] > .011
    np.testing.assert_allclose(backend.pose_last.numpy() @ backend.centered_from_original, result.pose, atol=1e-7)


def test_rerank_track_and_recover_preserve_an_off_origin_symmetry_axis():
    """Check symmetry-aware pose selection, tracking continuity and state after failed recovery."""
    backend = PlaneBackend([.024, 0.])
    group = SymmetryGroup.from_bop({"symmetries_continuous": [{"axis": [0, 0, 2], "offset": [18, -4, 7]}]})
    np.testing.assert_allclose(group.spin(0), np.eye(4), atol=1e-12)
    center = backend.mesh["center"].numpy()
    np.testing.assert_allclose(group.spin(np.pi) @ np.r_[center, 1.], np.r_[center, 1.], atol=1e-7)
    fixed = FixedFoundationPose(backend, symmetry=group, config={"enable_icp": False, "guard_every": 1})
    K, rgb, depth, mask = backend.frame()
    registered = fixed.register(K, rgb, depth, mask)
    assert registered.diag["selected_mode"] == 1 and registered.accept
    np.testing.assert_allclose(registered.pose, backend.true @ backend.centered_from_original, atol=1e-7)
    backend.next_track[:3, :3] = np.diag([-1., -1., 1.])
    tracked = fixed.track_one(rgb, depth, K, ob_mask=mask)
    assert tracked.accept and not tracked.diag["needs_reregistration"]
    np.testing.assert_allclose(tracked.pose, registered.pose, atol=1e-7)
    old_state = backend.pose_last.clone()
    fresh, replaced = fixed.recover(K, rgb, np.zeros_like(depth), mask)
    assert not replaced and fresh.status == "insufficient_depth"
    np.testing.assert_allclose(fixed.last_pose, tracked.pose)
    torch.testing.assert_close(backend.pose_last, old_state)


def test_near_sides_compare_only_their_disagreeing_visible_pixels():
    """Check the evidence costs in both orders using two local depth differences."""
    a = torch.zeros(80, 120)
    a[10:70, 10:110] = 1.
    b = a.clone()
    a[34:46, 20:32] -= .02
    b[34:46, 88:100] -= .02
    args = {"z_obs": a, "mask": a > 0, "tau": .005, "band_px": 1, "sliver_px": 3}
    forward = focused_evidence(a, b, **args)
    reverse = focused_evidence(b, a, **args)
    assert forward["pixels"] == reverse["pixels"] == 288
    assert forward["cost_a"] == reverse["cost_b"] == 0.
    assert forward["cost_b"] == reverse["cost_a"] == .5


def test_card_roundtrip_and_texture_seams(tmp_path):
    """Check per-face texture colors and persistence of a near-symmetry counterpart."""
    mesh = PlaneBackend([0.]).mesh
    v, f = mesh["vertices"].numpy(), mesh["faces"].numpy()
    uvs = np.array([[[.25, .5]] * 3, [[.75, .5]] * 3])
    texture = np.array([[[255, 0, 0], [0, 0, 255]]], dtype=np.uint8)
    points, colors = color_samples(v, f, n=100, uv=uvs, image=texture)
    assert len(points) == len(colors) == 100
    assert {tuple(c) for c in colors} == {(1., 0., 0.), (0., 0., 1.)}
    half_turn = SymmetryGroup.cyclic([0, 0, 1], 2).discrete[1]
    card = SymmetryCard.declare(near=[half_turn])
    path = tmp_path / "near.json"
    card.save(path)
    loaded = SymmetryCard.load(path)
    assert loaded.has_near and loaded.exact.is_trivial
    np.testing.assert_allclose(loaded.counterparts(np.eye(4))[0][1], half_turn)


def test_policy_options_reject_bad_values():
    """Check prior normalization and rejection of unknown options, bad types and invalid values."""
    with pytest.raises(TypeError, match="mapping"):
        FixConfig.from_mapping([])
    assert FixConfig.from_mapping({"icp_priors": ["frame"]}).icp_priors == ("frame",)
    for bad in ({"wrong": True}, {"enable_icp": "false"}, {"icp_kernel": "other"}, {"tau_min": float("nan")}):
        with pytest.raises(ValueError):
            FixConfig.from_mapping(bad)


def test_online_geometry_cache_requires_identical_topology():
    """Share a geometry map across mesh copies only when their faces match."""
    mesh = PlaneBackend([0.]).mesh
    v, f, diameter = mesh["vertices"].numpy(), mesh["faces"].numpy(), mesh["diameter"]
    original = SymmetryLearner(v, f, diameter, FixConfig())
    same = SymmetryLearner(v.copy(), f.copy(), diameter, FixConfig())
    other = SymmetryLearner(v, f[[0, 0]], diameter, FixConfig())
    original_map = original.selfmap
    same.share_geometry(original)
    other.share_geometry(original)
    assert same.selfmap is original_map
    assert other.selfmap is not original_map


def test_card_input_requires_rigid_finite_transforms_and_valid_axes():
    """Validate rigid transforms and finite symmetry axes for both exact and near symmetries."""
    shear = np.eye(4)
    shear[0, 1] = 0.25   # determinant is one but the columns are not orthogonal
    invalid_translation = np.eye(4)
    invalid_translation[0, 3] = np.nan
    reflection = np.diag([-1., 1., 1., 1.])
    for matrix in (shear, invalid_translation, reflection):
        with pytest.raises(ValueError, match="Symmetry transform"):
            SymmetryGroup(discrete=[matrix])
        with pytest.raises(ValueError, match="Symmetry transform"):
            SymmetryCard.declare(near=[matrix])
    for axis, point in (([0, 0, 0], [0, 0, 0]), ([np.nan, 0, 0], [0, 0, 0]), ([0, 0, 1], [0, np.inf, 0])):
        with pytest.raises(ValueError, match="Symmetry axis"):
            SymmetryGroup.axial(axis, point)
        with pytest.raises(ValueError, match="Symmetry axis"):
            SymmetryCard.declare(near_axes=[(axis, point)])
    card = SymmetryCard.declare(near_axes=[([0, 0, 4], [.01, 0., 0.])])
    np.testing.assert_allclose(card.near_axes[0]["axis"], [0, 0, 1])
