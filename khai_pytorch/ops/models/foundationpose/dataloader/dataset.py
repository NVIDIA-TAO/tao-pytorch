# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Read posed RGB-D instances from a BOP scene-wise dataset."""
import json
from functools import lru_cache
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from torch.utils.data import Dataset

from khai_pytorch.ops.models.foundationpose.dataloader.ply import read_mesh


def _child(root, *parts):
    """Resolve a dataset path and reject paths outside its root."""
    path = root.joinpath(*parts).resolve()
    if not path.is_relative_to(root):
        raise ValueError(f"Path escapes dataset directory {root}: {path}")
    return path


@lru_cache(maxsize=32)
def _read_bop_index(path):
    """Scene/model records are keyed by numeric IDs, sometimes zero-padded in JSON."""
    with path.open(encoding="utf-8") as stream:
        raw = json.load(stream)
    index = {int(key): record for key, record in raw.items()}
    if len(index) != len(raw):
        raise ValueError(f"Duplicate numeric IDs in {path}")
    return index


def _ids(row):
    """Validate and return the BOP scene, image and instance indices."""
    names = ("scene_id", "im_id", "gt_id")
    if not all(type(row.get(key)) is int and row[key] >= 0 for key in names):
        raise ValueError(f"BOP rows require nonnegative integer {names}: {row}")
    return tuple(row[key] for key in names)


def _rgb_path(scene, im_id):
    """Find the RGB image for a frame across the supported BOP file extensions."""
    for suffix in (".png", ".jpg", ".jpeg", ".tif"):
        path = _child(scene, "rgb", f"{im_id:06d}{suffix}")
        if path.is_file():
            return path
    raise FileNotFoundError(f"Missing RGB image {im_id} under {scene / 'rgb'}")


def iter_rows(root, split, models_dir="models", scenes=None):
    """Yield annotated instances, skipping those marked invisible in scene_gt_info.json."""
    root = Path(root).resolve()
    split_dir = _child(root, split)
    models = _child(root, models_dir)
    if not split_dir.is_dir() or not models.is_dir():
        raise FileNotFoundError(f"BOP split or model folder missing: {split_dir}, {models}")
    if scenes is None:
        scene_ids = sorted(int(p.name) for p in split_dir.iterdir() if p.is_dir() and p.name.isdigit())
    else:
        scene_ids = sorted(set(scenes))
    for scene_id in scene_ids:
        scene = _child(split_dir, f"{scene_id:06d}")
        gt = _read_bop_index(_child(scene, "scene_gt.json"))
        cameras = _read_bop_index(_child(scene, "scene_camera.json"))
        info_file = _child(scene, "scene_gt_info.json")
        info = _read_bop_index(info_file) if info_file.is_file() else {}
        for im_id, gt_rows in sorted(gt.items()):
            if im_id not in cameras:
                raise ValueError(f"{scene}: frame {im_id} has no camera calibration")
            depth = _child(scene, "depth", f"{im_id:06d}.png")
            if not depth.is_file():
                raise FileNotFoundError(depth)
            relative_rgb = _rgb_path(scene, im_id).relative_to(root).as_posix()
            for gt_id, target in enumerate(gt_rows):
                if im_id in info and info[im_id][gt_id].get("visib_fract", 1.0) <= 0:
                    continue
                obj_id = target["obj_id"]
                mesh_path = _child(models, f"obj_{obj_id:06d}.ply")
                if not mesh_path.is_file():
                    raise FileNotFoundError(mesh_path)
                yield {
                    "scene_id": scene_id,
                    "im_id": im_id,
                    "gt_id": gt_id,
                    "obj_id": obj_id,
                    "image_id": f"{scene_id:06d}/{im_id:06d}/{gt_id:06d}",
                    "file_name": relative_rgb,
                }


def _stack_fields(element, names):
    """Read named PLY fields as columns of a float32 array."""
    return np.column_stack([element[name] for name in names]).astype(np.float32)


def _load_mesh(path, info, *, recompute_normals=False):
    """Load a centered triangle mesh, keeping its original center and diameter in metres."""
    verts, polygons, texture_names = read_mesh(path)
    fields = set(verts)
    face_fields = set(polygons)
    indices = "vertex_indices" if "vertex_indices" in face_fields else "vertex_index"
    faces = polygons[indices].astype(np.int64)
    vertices = _stack_fields(verts, ("x", "y", "z")) * 0.001
    if faces.ndim != 2 or faces.shape[1] != 3 or not faces.size:
        raise ValueError(f"{path}: BOP mesh must have triangular faces")
    if faces.min() < 0 or faces.max() >= len(vertices) or not np.isfinite(vertices).all():
        raise ValueError(f"{path}: invalid mesh vertices or face indices")
    center = (vertices.min(0) + vertices.max(0)) / 2
    vertices -= center
    diameter = float(info["diameter"]) * 0.001
    if not np.isfinite(diameter) or diameter <= 0:
        raise ValueError(f"{path}: invalid model diameter in models_info.json")
    if not recompute_normals and {"nx", "ny", "nz"} <= fields:
        normals = _stack_fields(verts, ("nx", "ny", "nz"))
    else:
        triangles = vertices[faces]
        face_normals = np.cross(triangles[:, 1] - triangles[:, 0], triangles[:, 2] - triangles[:, 0])
        face_normals /= np.maximum(np.linalg.norm(face_normals, axis=1, keepdims=True), 1e-15)
        normals = np.zeros_like(vertices)
        for corner in range(3):
            edge_a = triangles[:, (corner + 1) % 3] - triangles[:, corner]
            edge_b = triangles[:, (corner + 2) % 3] - triangles[:, corner]
            angle = np.arctan2(np.linalg.norm(np.cross(edge_a, edge_b), axis=1), (edge_a * edge_b).sum(1))
            np.add.at(normals, faces[:, corner], angle[:, None] * face_normals)
    normals /= np.maximum(np.linalg.norm(normals, axis=-1, keepdims=True), 1e-15)
    mesh = {
        "vertices": torch.from_numpy(vertices),
        "faces": torch.from_numpy(faces),
        "normals": torch.from_numpy(normals),
        "center": torch.from_numpy(center),
        "diameter": diameter,
    }
    if texture_names:
        if len(texture_names) != 1:
            raise ValueError(f"{path}: one BOP texture image per model is required")
        if "texcoord" in face_fields:
            uv = polygons["texcoord"].astype(np.float32).reshape(len(faces), 3, 2)
        else:
            keys = next((p for p in (("texture_u", "texture_v"), ("u", "v"), ("s", "t"))
                         if set(p) <= fields), None)
            if keys is None:
                raise ValueError(f"{path}: texture named without face or vertex UV coordinates")
            uv = _stack_fields(verts, keys)[faces]
        with Image.open(_child(path.parent, texture_names[0])) as im:
            mesh["texture"] = torch.from_numpy(np.array(im.convert("RGB")))
        mesh["face_uv"] = torch.from_numpy(uv)
    else:
        color = (_stack_fields(verts, ("red", "green", "blue")) / 255
                 if {"red", "green", "blue"} <= fields else np.full_like(vertices, 128 / 255))
        mesh["colors"] = torch.from_numpy(color)
    return mesh


@lru_cache(maxsize=16)
def _mesh(models_dir, obj_id, *, recompute_normals=False):
    """Load and cache one object mesh for the requested normal calculation."""
    path = _child(models_dir, f"obj_{obj_id:06d}.ply")
    info = _read_bop_index(_child(models_dir, "models_info.json"))[obj_id]
    return _load_mesh(path, info, recompute_normals=recompute_normals)


def _camera_frame(root, scene, im_id, row):
    """Read the aligned RGB, metric depth and OpenCV intrinsics shared by training and inference."""
    camera = _read_bop_index(_child(scene, "scene_camera.json"))[im_id]
    rgb_path = _rgb_path(scene, im_id)
    if "file_name" in row and _child(root, row["file_name"]) != rgb_path:
        raise ValueError(f"BOP row file_name disagrees with scene_id/im_id: {row}")
    with Image.open(rgb_path) as im:
        rgb = torch.from_numpy(np.array(im.convert("RGB")))
    with Image.open(_child(scene, "depth", f"{im_id:06d}.png")) as im:
        depth = torch.from_numpy(np.array(im, dtype=np.float32))
    scale = float(camera["depth_scale"]) * 0.001
    if not np.isfinite(scale) or scale <= 0 or depth.shape != rgb.shape[:2]:
        raise ValueError(f"Invalid BOP depth or unaligned RGB-D for {scene}/{im_id}")
    depth *= scale
    K = torch.tensor(camera["cam_K"], device="cpu", dtype=torch.float32).reshape(3, 3)
    if not (torch.isfinite(K).all() and K[0, 0] > 0 and K[1, 1] > 0):
        raise ValueError(f"Invalid BOP calibration for {scene}/{im_id}")
    return rgb, depth, K


class BOPDataset(Dataset):
    """BOP training instances in metres, using OpenCV camera axes (right, down, forward)."""

    def __init__(self, root, split, models_dir="models", rows=None):
        """Select instances from the split, an iterable of rows, or a JSONL manifest."""
        self.root = Path(root).resolve()
        self.split = _child(self.root, split)
        self.models_dir = _child(self.root, models_dir)
        if isinstance(rows, (str, Path)):
            with Path(rows).open(encoding="utf-8") as stream:
                rows = [json.loads(line) for line in stream if line.strip()]
        self.rows = list(iter_rows(self.root, split, models_dir) if rows is None else rows)
        if not self.rows:
            raise ValueError("No annotated BOP instances were selected")
        for row in self.rows:
            _ids(row)

    def __len__(self):
        """Return the number of selected object instances."""
        return len(self.rows)

    def __getitem__(self, index):
        """Return RGB-D, intrinsics, the mesh and its centered-mesh-to-camera pose."""
        row = self.rows[index]
        scene_id, im_id, gt_id = _ids(row)
        scene = _child(self.split, f"{scene_id:06d}")
        instances = _read_bop_index(_child(scene, "scene_gt.json"))[im_id]
        if gt_id >= len(instances):
            raise ValueError(f"BOP scene {scene_id}, image {im_id}: gt_id {gt_id} is out of range "
                             f"for {len(instances)} annotated instances")
        gt = instances[gt_id]
        obj_id = gt["obj_id"]
        if "obj_id" in row and obj_id != row["obj_id"]:
            raise ValueError(f"BOP row object {row['obj_id']} disagrees with GT object {obj_id}")
        rgb, depth, K = _camera_frame(self.root, scene, im_id, row)
        pose = torch.eye(4, dtype=torch.float32, device="cpu")
        pose[:3, :3] = torch.tensor(gt["cam_R_m2c"], device="cpu", dtype=torch.float32).reshape(3, 3)
        pose[:3, 3] = torch.tensor(gt["cam_t_m2c"], device="cpu", dtype=torch.float32).reshape(3) * 0.001
        if not torch.isfinite(pose).all():
            raise ValueError(f"Invalid BOP calibration or pose for {scene}/{im_id}/{gt_id}")
        mesh = _mesh(self.models_dir, obj_id)
        pose[:3, 3] += pose[:3, :3] @ mesh["center"]
        return {
            "rgb": rgb,
            "depth": depth,
            "K": K,
            "pose": pose,
            "mesh": mesh,
            "scene_id": scene_id,
            "im_id": im_id,
            "gt_id": gt_id,
            "obj_id": obj_id,
        }
