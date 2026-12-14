# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Export selected prepared FoundationPose GSO/Objaverse views to a new BOP RGB-D dataset.

This offline reader needs SciPy, NumPy, Pillow, the foundationposev2 release readers,
and the original scene ZIPs for registered depth. Select one indexed source split per output.
Each BOP scene contains one source view. annotations.jsonl retains the original scene, view,
instance, asset and scale for each row. Use it as --data and the output root as --images.
"""

import argparse
import json
import sqlite3
import sys
import tempfile
from contextlib import closing
from importlib import import_module
from io import BytesIO
from pathlib import Path

import numpy as np
from PIL import Image

from khai_pytorch.ops.models.foundationpose.utils.mesh import mesh_diameter


def _database(path):
    """Open an immutable release index for read-only access."""
    return sqlite3.connect(path.resolve().as_uri() + "?mode=ro&immutable=1", uri=True)


def _write_mesh(path, attributes, faces, comments=()):
    """Write per-vertex numeric attributes and triangular faces in binary little-endian PLY 1.0."""
    names = {
        "i1": "char",
        "u1": "uchar",
        "i2": "short",
        "u2": "ushort",
        "i4": "int",
        "u4": "uint",
        "f4": "float",
        "f8": "double",
    }
    dtype = np.dtype([(name, column.dtype.newbyteorder("<")) for name, column in attributes.items()])
    vertices = np.empty(len(attributes["x"]), dtype=dtype)
    header = ["ply", "format binary_little_endian 1.0", *(f"comment {text}" for text in comments),
              f"element vertex {len(vertices)}"]
    for name, column in attributes.items():
        vertices[name] = column
        header.append(f"property {names[column.dtype.str[1:]]} {name}")
    triangles = np.empty(len(faces), dtype=[("count", "u1"), ("indices", "<i4", (3,))])
    triangles["count"] = 3
    triangles["indices"] = faces
    header.extend([f"element face {len(faces)}", "property list uchar int vertex_indices", "end_header"])
    with Path(path).open("wb") as stream:
        stream.write(("\n".join(header) + "\n").encode("utf-8"))
        vertices.tofile(stream)
        triangles.tofile(stream)


def _model(directory, obj_id, payload, scale):
    """Keep the authored origin, bake the instance scale into vertices, and write metric BOP metadata."""
    with np.load(BytesIO(payload), allow_pickle=False) as data:
        used, indices = np.unique(data["faces"].reshape(-1), return_inverse=True)
        faces = indices.reshape(-1, 3)
        points = (data["vertices"][used] * scale) * 1000  # metres -> BOP millimetres
        normals = data["normals"][used] / scale
        normals /= np.maximum(np.linalg.norm(normals, axis=1, keepdims=True), 1e-12)
        attrs = dict(zip(("x", "y", "z", "nx", "ny", "nz"), np.column_stack((points, normals)).T))
        texture_name = f"obj_{obj_id:06d}.png"
        comments = []
        if "texture" in data:
            uv = data["uv"][used].copy()
            # Translating a whole tiled UV island by integer tile counts preserves wrapping.
            # Skip the model when float32 UV outliers cannot be fixed by a common whole-tile offset.
            for axis in uv.T:
                if np.abs(axis).max() >= 2**24:
                    if np.ptp(axis.astype(np.float64)) > 1024:
                        return None
                    axis -= np.floor(np.float64(axis.min()))
            attrs.update(texture_u=uv[:, 0], texture_v=uv[:, 1])
            (directory / texture_name).write_bytes(data["texture"].tobytes())
            comments.append("TextureFile " + texture_name)
        else:
            attrs.update(zip(("red", "green", "blue"), data["colors"][used, :3].T))
    _write_mesh(directory / f"obj_{obj_id:06d}.ply", attrs, faces, comments)
    return {
        "diameter": mesh_diameter(points),
        **dict(zip(("min_x", "min_y", "min_z"), points.min(0).tolist())),
        **dict(zip(("size_x", "size_y", "size_z"), np.ptp(points, axis=0).tolist())),
    }


def _write_depth(path, z):
    """Write a uint16 depth image with zero for missing data and return millimetres per count."""
    valid = z > 0
    scale_mm = max(0.1, float(z.max()) * 1000 / 65535)
    counts = np.zeros(z.shape, dtype=np.uint16)
    counts[valid] = np.clip(np.rint(z[valid].astype(np.float64) * 1000 / scale_mm), 1, 65535).astype(np.uint16)
    Image.fromarray(counts).save(path)
    return scale_mm


def _export(args, dest, read_view, depth_reader):
    """Write usable release instances as BOP scenes and return counts of views, instances and models."""
    base = args.root / "full_training"
    excluded = json.loads((base / "geometry_quality.json").read_text())["excluded"].get(args.dataset, {})
    split = "train_pbr" if args.split == "train" else "val"
    model_dir = dest / "models"
    model_dir.mkdir()
    info, ids = {}, {}
    num_views = num_rows = 0
    sql = "SELECT id,archive,scene,rgb FROM views WHERE dataset=? AND split=? AND id>=? ORDER BY id"
    with closing(_database(base / "index.sqlite3")) as db, closing(depth_reader(args.root, db)) as depths, \
            (dest / "annotations.jsonl").open("w", encoding="utf-8") as rows:
        for view_id, archive, source_scene, rgb_member in db.execute(sql, (args.dataset, args.split, args.start_view)):
            scene = dest / split / f"{view_id:06d}"
            with closing(_database(base / "observations" / args.dataset / (Path(archive).stem + ".sqlite3"))) as obs:
                if obs.execute("SELECT 1 FROM unusable WHERE view_id=?", (view_id,)).fetchone():
                    continue
                image = read_view(obs, view_id)
            z = depths.read(view_id, image["rgb"].shape[:2])
            camera_gt, selected = [], []
            for record in image["obs"]:
                mask = image["seg"] == record["unique_id"]
                if not (mask & (z > 0)).any():
                    continue
                mesh_zip, uid = db.execute("SELECT archive,asset_uid FROM meshes WHERE dataset=? AND uid=?",
                                           (args.dataset, record["uid"])).fetchone()
                if uid in excluded:
                    continue
                scale = record["scale"]
                key = (uid, tuple(scale.tolist()))
                if key not in ids:
                    with closing(_database(base / "geometry" / Path(mesh_zip).with_suffix(".sqlite3"))) as geometry:
                        payload, reason = geometry.execute("SELECT payload,reason FROM geometry WHERE uid=?",
                                                           (uid,)).fetchone()
                    obj_id = len(info) + 1
                    model_info = None if reason else _model(model_dir, obj_id, payload, scale)
                    ids[key] = obj_id if model_info else None
                    if model_info:
                        info[obj_id] = model_info
                obj_id = ids[key]
                if obj_id is None:
                    continue
                gt_id = len(camera_gt)
                pose = record["ob_in_cam"]  # scaled mesh's authored frame -> OpenCV camera, translation in metres
                camera_gt.append(
                    {
                        "obj_id": obj_id,
                        "cam_R_m2c": pose[:3, :3].ravel().tolist(),
                        "cam_t_m2c": (pose[:3, 3] * 1000).tolist(),
                    }
                )
                selected.append(
                    {
                        "scene_id": view_id,
                        "im_id": 0,
                        "gt_id": gt_id,
                        "obj_id": obj_id,
                        "image_id": f"{view_id:06d}/000000/{gt_id:06d}",
                        "file_name": f"{split}/{view_id:06d}/rgb/000000.png",
                        "dataset": args.dataset,
                        "source_split": args.split,
                        "archive": archive,
                        "source_scene": source_scene,
                        "source_rgb": rgb_member,
                        "instance_id": record["unique_id"],
                        "asset_uid": uid,
                        "mesh_scale": scale.tolist(),
                    }
                )
                (scene / "mask_visib").mkdir(parents=True, exist_ok=True)
                Image.fromarray(mask.astype(np.uint8) * 255).save(scene / "mask_visib" / f"000000_{gt_id:06d}.png")
                if args.objects_per_view and len(camera_gt) >= args.objects_per_view:
                    break
            if not camera_gt:
                continue
            for directory in ("rgb", "depth"):
                (scene / directory).mkdir()
            Image.fromarray(image["rgb"]).save(scene / "rgb" / "000000.png")
            camera = {
                "cam_K": image["K"].ravel().tolist(),
                "depth_scale": _write_depth(scene / "depth" / "000000.png", z),
            }
            (scene / "scene_gt.json").write_text(json.dumps({"0": camera_gt}))
            (scene / "scene_camera.json").write_text(json.dumps({"0": camera}))
            for row in selected:
                rows.write(json.dumps(row) + "\n")
            num_rows += len(selected)
            num_views += 1
            if num_views >= args.views:
                break
    if not num_views:
        raise ValueError("The selected source split and view range have no usable RGB-D instances")
    (model_dir / "models_info.json").write_text(json.dumps(info, indent=2) + "\n")
    return {"split": split, "views": num_views, "instances": num_rows, "scaled_models": len(info)}


def main():
    """Export a release split using the readers from the checkout selected on the command line."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--reader-project", type=Path, required=True, help="foundationposev2 checkout with release readers")
    parser.add_argument("--root", type=Path, required=True, help="Public release root containing full_training and scene ZIPs")
    parser.add_argument("--output", type=Path, required=True, help="New BOP dataset directory")
    parser.add_argument("--dataset", choices=("gso", "objaverse_path_tracing"), required=True)
    parser.add_argument("--split", choices=("train", "val"), default="train", help="Original scene-grouped release split")
    parser.add_argument("--views", type=int, required=True, help="Maximum number of usable source views")
    parser.add_argument("--start-view", type=int, default=0, help="Inclusive public source view ID")
    parser.add_argument("--objects-per-view", type=int, help="Maximum usable instances per view (default: all)")
    args = parser.parse_args()
    if args.views < 1 or args.start_view < 0 or (args.objects_per_view is not None and args.objects_per_view < 1):
        parser.error("views/objects-per-view must be positive and start-view nonnegative")
    if args.output.exists():
        raise FileExistsError(args.output)
    if not (args.reader_project / "learning/datasets/exp06_depth.py").is_file():
        parser.error("--reader-project must contain learning/datasets/exp06_depth.py")
    # Only the optional offline export needs the caller's release readers.
    args.output.parent.mkdir(parents=True, exist_ok=True)
    sys.path.insert(0, str(args.reader_project.resolve()))
    try:
        depth_reader = import_module("learning.datasets.exp06_depth").ReleaseDepth
        read_view = import_module("learning.datasets.release_scenes").read_prepared_view
        with tempfile.TemporaryDirectory(dir=args.output.parent, prefix=".public-bop-") as tmp:
            stage = Path(tmp) / "dataset"
            stage.mkdir()
            summary = _export(args, stage, read_view, depth_reader)
            stage.rename(args.output)
    finally:
        sys.path.pop(0)
    print(json.dumps({"root": str(args.output), **summary}))


if __name__ == "__main__":
    main()
