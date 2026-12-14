# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""An analytic, off-center cuboid checks BOP units, pose centering and paired crops."""
import json
from types import SimpleNamespace

import numpy as np
import pytest
import torch
from khai_pytorch.ops.models.foundationpose.dataloader import BOPDataset, render_pairs
from khai_pytorch.ops.models.foundationpose.dataloader.inference import load_frame
from khai_pytorch.ops.models.foundationpose.dataloader.render import _pack
from khai_pytorch.ops.models.foundationpose.dataloader.training_crop import (
    crop_observation,
)
from khai_pytorch.ops.models.foundationpose.inference.runtime import (
    FoundationPoseRuntime,
)
from khai_pytorch.ops.models.foundationpose.scripts.train import FoundationPoseTrainer
from PIL import Image
from torch import nn
from torch.utils.data import Subset


def write_cuboid_scene(root):
    """Write three BOP RGB-D frames and their annotated poses for an off-center cuboid."""
    # Authored in mm. The mesh origin differs from its bounding-box center.
    models = root / "models"
    models.mkdir(parents=True)
    vertices = [(x, y, z) for z in (-10, 20) for y in (-25, 25) for x in (-25, 55)]
    faces = [(0, 2, 3), (0, 3, 1), (4, 5, 7), (4, 7, 6), (0, 1, 5), (0, 5, 4),
             (2, 6, 7), (2, 7, 3), (0, 4, 6), (0, 6, 2), (1, 3, 7), (1, 7, 5)]
    header = ("ply\nformat ascii 1.0\nelement vertex 8\nproperty float x\nproperty float y\nproperty float z\n"
              "property uchar red\nproperty uchar green\nproperty uchar blue\nelement face 12\n"
              "property list uchar int vertex_indices\nend_header\n")
    (models / "obj_000001.ply").write_text(header + "".join(f"{x} {y} {z} 160 90 30\n" for x, y, z in vertices)
                                         + "".join(f"3 {a} {b} {c}\n" for a, b, c in faces))
    (models / "models_info.json").write_text(json.dumps({"1": {"diameter": np.linalg.norm([80, 50, 30])}}))
    scene = root / "train_pbr" / "000000"
    (scene / "rgb").mkdir(parents=True)
    (scene / "depth").mkdir()
    cameras, poses = {}, {}
    y, x = np.mgrid[:96, :128]
    for index in range(3):
        dx = 5 * index
        inside = ((x - 64) * 590 / 400 >= -25 + dx) & ((x - 64) * 590 / 400 <= 55 + dx)
        inside &= abs((y - 48) * 590 / 400) <= 25
        color = np.zeros((96, 128, 3), dtype=np.uint8)
        color[inside] = (160, 90, 30)
        Image.fromarray(color).save(scene / "rgb" / f"{index:06d}.png")
        depth = np.where(inside, 1180, 3000).astype(np.uint16)
        Image.fromarray(depth).save(scene / "depth" / f"{index:06d}.png")
        cameras[str(index)] = {"cam_K": [400, 0, 64, 0, 400, 48, 0, 0, 1], "depth_scale": 0.5}
        poses[str(index)] = [{"obj_id": 1, "cam_R_m2c": np.eye(3).flatten().tolist(), "cam_t_m2c": [dx, 0, 600]}]
    (scene / "scene_camera.json").write_text(json.dumps(cameras))
    (scene / "scene_gt.json").write_text(json.dumps(poses))


def test_metric_center_and_crops(tmp_path):
    """Check depth in metres, the centered pose and agreement between paired center pixels."""
    write_cuboid_scene(tmp_path)
    data = BOPDataset(tmp_path, "train_pbr")
    assert len(data) == 3
    item = data[0]
    torch.testing.assert_close(item["pose"][:3, 3], torch.tensor([0.015, 0., 0.605]))
    assert item["depth"][48, 64].item() == pytest.approx(0.59)
    for head in ("refiner", "scorer"):
        rendered, observed = render_pairs(item, item["pose"][None], head)
        assert rendered.shape == observed.shape == (1, 6, 160, 160)
        assert rendered.isfinite().all() and observed.isfinite().all()
        center = (0, slice(3, 6), 80, 80)
        assert rendered[0, 5, 80, 80] < -0.2
        torch.testing.assert_close(rendered[center], observed[center], atol=0.04, rtol=0)


def test_archived_training_observation_on_fractional_crops():
    """Match archived uint8 interpolation, round-trip camera rays, near-depth masking and zero padding."""
    y, x = np.mgrid[:5, :7]
    rgb = np.stack(((2 * x + y) * 9 % 255, 27 * y % 255, (x // 3 + y // 2) % 2 * 225), axis=-1).astype(np.uint8)
    depth = (0.06 + 0.0003 * x + 0.00025 * y + 0.023 * np.sin(x / 9)).astype(np.float32)
    depth[(x + 2 * y) % 12 < 2] = 0
    depth[(x + y) % 7 == 0] = 0.6
    K = torch.tensor([[7 / 1.2, 0, 3], [0, 6.5, 2], [0, 0, 1]])
    transforms = torch.tensor([[[0.8, 0, 1.25], [0, 1.1, -0.8], [0, 0, 1]],
                               [[1.3, 0, -2.7], [0, 1.2, 1.1], [0, 0, 1]],
                               [[1, 0, 40], [0, 1, 40], [0, 0, 1]]])
    color, xyz = crop_observation(rgb, depth, K, transforms, 5)
    # Golden pixels from the archived WebDataset reader and H5 XYZ transform.
    expected_red = torch.tensor([[0, 4, 23, 46, 68], [0, 10, 32, 54, 77], [0, 16, 40, 62, 85],
                                 [0, 21, 48, 71, 93], [0, 15, 33, 47, 61]])
    torch.testing.assert_close(color[0, 0], expected_red.float() / 255, rtol=0, atol=0)
    assert color[2].count_nonzero() == xyz[2].count_nonzero() == 0
    poses = torch.eye(4).repeat(3, 1, 1)
    poses[:, 2, 3] = 0.18
    refiner = _pack(color, xyz, poses, 0.51, "refiner")
    scorer = _pack(color, xyz, poses, 0.51, "scorer")
    torch.testing.assert_close(refiner[0, 3:, 2, 2], torch.tensor([-0.08551301, 0.03837122, -0.45646945]))
    # A half-pixel boundary selects camera column 4 and either neighbouring row,
    # depending on the numerical backend. Each possible XYZ must be a measured ray.
    u = 4
    expected = []
    for v in (0, 1):
        ray = torch.stack(((u - K[0, 2]) / K[0, 0], (v - K[1, 2]) / K[1, 1], K[2, 2]))
        expected.append((ray * float(depth[v, u]) - poses[1, :3, 3]) / 0.255)
    assert any(torch.allclose(refiner[1, 3:, 2, 2], ray, atol=1e-6) for ray in expected)
    assert scorer[:2, 3:, 2, 2].count_nonzero() == 0


def test_training_observation_changes_only_the_observed_branch(tmp_path):
    """Exercise both training heads through their public crop entry point with the same rendered candidate."""
    write_cuboid_scene(tmp_path)
    item = BOPDataset(tmp_path, "train_pbr")[0]
    for kind in ("refiner", "scorer"):
        poses = item["pose"][None]
        candidate, inference = render_pairs(item, poses, kind)
        training_candidate, training = render_pairs(item, poses, kind, training=True)
        torch.testing.assert_close(training_candidate, candidate, rtol=0, atol=0)
        assert not torch.equal(training[:, :3], inference[:, :3])
        assert training.isfinite().all()


def test_runtime_renders_metric_rays_in_numpy_integer_roi(tmp_path):
    """Check the principal ray and surface normal in a padded, integer-valued crop."""
    write_cuboid_scene(tmp_path)
    item = BOPDataset(tmp_path, "train_pbr")[0]
    runtime = FoundationPoseRuntime(torch.nn.ModuleDict(), item["mesh"], device="cpu")
    roi = np.array([-10, -20, 206, 140], dtype=np.int64)
    depth, xyz, normal = runtime.render(item["K"], 96, 128, roi, item["pose"][None])
    assert depth.shape == (1, 160, 216)
    # Principal ray (64,48) in the image lies at (74,68) within this padded ROI.
    torch.testing.assert_close(xyz[0, 68, 74], torch.tensor([0., 0., 0.59]), atol=1e-6, rtol=0)
    torch.testing.assert_close(normal[0, 68, 74].norm(), torch.tensor(1.))


def test_stale_instance_id_does_not_truncate_bop_iteration(tmp_path):
    """Require a stale BOP instance index to raise during dataset iteration."""
    write_cuboid_scene(tmp_path)
    rows = list(BOPDataset(tmp_path, "train_pbr").rows)
    rows[1] = {**rows[1], "gt_id": 1}
    data = BOPDataset(tmp_path, "train_pbr", rows=rows)
    with pytest.raises(ValueError, match=r"scene 0, image 1: gt_id 1 is out of range"):
        list(data)


def test_bop_numeric_ids_and_column_translation(tmp_path):
    """Read zero-padded BOP frame IDs and column-vector translations."""
    write_cuboid_scene(tmp_path)
    scene_gt = tmp_path / "train_pbr/000000/scene_gt.json"
    records = json.loads(scene_gt.read_text())
    for instances in records.values():
        for instance in instances:
            instance["cam_t_m2c"] = [[v] for v in instance["cam_t_m2c"]]
    scene_gt.write_text(json.dumps({key.zfill(6): value for key, value in records.items()}))
    item = BOPDataset(tmp_path, "train_pbr")[1]
    assert item["im_id"] == 1
    torch.testing.assert_close(item["pose"][:3, 3], torch.tensor([0.020, 0., 0.605]))


def test_validation_propagates_failed_sample_lookup():
    """Require validation to propagate an invalid index in the middle of a subset."""
    # The second selected index is stale. Reporting metrics on the first
    # sample alone would silently discard both the failure and the last sample.
    validation = Subset([0, 1, 2], [0, 3, 2])
    zero = torch.tensor(0.)
    trainer = SimpleNamespace(validation=validation, model=torch.nn.Identity(), stage="refiner",
                              _loss_terms=lambda items, epoch: (zero, len(items), zero, 0))
    with pytest.raises(IndexError):
        FoundationPoseTrainer.on_epoch_end(trainer, 0, 0.)


def test_joint_ranking_reaches_refiner(tmp_path):
    """A ranking-only backward pass must traverse the second, updated-pose render."""

    class Refiner(nn.Module):
        """Predict the same learnable translation for every rendered crop."""

        def __init__(self):
            """Initialize the shared translation offset at zero."""
            super().__init__()
            self.offset = nn.Parameter(torch.zeros(3))

        def forward(self, rendered, observed):
            """Return the learned translation and zero rotation for each candidate."""
            translation = self.offset.expand(len(rendered), 3)
            return {"trans": translation, "rot": torch.zeros_like(translation)}

    class Scorer(nn.Module):
        """Score candidates using the difference between rendered and observed depth channels."""

        def forward(self, rendered, observed, L):
            """Group scaled mean squared depth differences into sets of L logits."""
            # A small scale keeps ranking pairs inside the hinge margin.
            signal = (rendered[:, 5] - observed[:, 5]).square().mean(dim=(1, 2))
            return {"score_logit": (0.01 * signal).reshape(-1, L)}

    write_cuboid_scene(tmp_path)
    item = BOPDataset(tmp_path, "train_pbr")[0]
    heads = nn.ModuleDict({"refiner": Refiner(), "scorer": Scorer()})
    pack = SimpleNamespace(model=heads, device=torch.device("cpu"), config={"seed": 0, "train": {"stage": "joint"}})
    trainer = FoundationPoseTrainer(pack)
    trainer.setup()
    _, _, ranking, pairs = trainer._loss_terms([item], 0)
    assert pairs > 0
    ranking.backward()
    grad = heads.refiner.offset.grad
    assert torch.isfinite(grad).all() and grad.abs().sum() > 0


def test_inference_reads_measured_frame_without_pose_labels(tmp_path):
    """Load calibration, RGB-D and an optional instance mask from an unannotated frame."""
    write_cuboid_scene(tmp_path)
    scene = tmp_path / "train_pbr/000000"
    (scene / "scene_gt.json").unlink()
    mask = np.zeros((96, 128), np.uint8)
    mask[47:50, 63:66] = 255
    (scene / "mask_visib").mkdir()
    Image.fromarray(mask).save(scene / "mask_visib/000000_000007.png")
    row = {"scene_id": 0, "im_id": 0, "obj_id": 1, "gt_id": 7, "cam_t_m2c": [999, 999, 999]}
    config = {"split": "train_pbr", "models_dir": "models"}
    sample = load_frame(tmp_path, config, row)
    assert "pose" not in sample and "cam_t_m2c" not in sample
    assert sample["depth"][48, 64] == pytest.approx(.59)
    assert sample["K"][0, 0] == 400
    assert sample["rgb"].shape == (96, 128, 3) and sample["rgb"].dtype == np.uint8
    np.testing.assert_array_equal(sample["mask"], mask > 0)
    no_mask = {key: value for key, value in row.items() if key != "gt_id"}
    assert load_frame(tmp_path, config, no_mask)["mask"] is None
    with pytest.raises(ValueError, match="escapes"):
        load_frame(tmp_path, config, {**row, "mask_file": "../mask.png"})
    with pytest.raises(ValueError, match="one channel aligned"):
        load_frame(tmp_path, config, {**row, "mask_file": "train_pbr/000000/rgb/000000.png"})
