# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Load a measured BOP RGB-D frame, CAD and optional instance mask without pose annotations."""
from pathlib import Path

import numpy as np
from PIL import Image

from khai_pytorch.ops.models.foundationpose.dataloader.dataset import (
    _camera_frame,
    _child,
    _mesh,
    _read_bop_index,
)


def _index(row, name, minimum=0):
    """Read an integer index from an inference row and enforce its lower bound."""
    value = row.get(name)
    if type(value) is not int or value < minimum:
        raise ValueError(f"Inference row requires integer {name} >= {minimum}")
    return value


def _asset(root, name):
    """Resolve a relative asset name within the BOP root."""
    if not isinstance(name, str) or not name or Path(name).is_absolute():
        raise ValueError("Inference asset names must be relative to the BOP root")
    return _child(root, name)


def load_frame(root, dataset, row):
    """A row identifies its mesh explicitly. gt_id, when supplied, selects a mask filename only."""
    root = Path(root).resolve()
    scene_id, im_id, obj_id = _index(row, "scene_id"), _index(row, "im_id"), _index(row, "obj_id", 1)
    scene = _child(root, dataset["split"], f"{scene_id:06d}")
    models = _child(root, dataset["models_dir"])
    rgb, depth, K = _camera_frame(root, scene, im_id, row)

    mask = None
    mask_path = None
    if row.get("mask_file") is not None:
        mask_path = _asset(root, row["mask_file"])
    elif row.get("gt_id") is not None:
        mask_path = _child(scene, "mask_visib", f"{im_id:06d}_{_index(row, 'gt_id'):06d}.png")
    if mask_path is not None:
        with Image.open(mask_path) as image:
            values = np.asarray(image)
            if values.shape != tuple(depth.shape):
                raise ValueError(f"Instance mask {mask_path} must have one channel aligned to RGB-D")
            mask = values != 0

    card_file = _asset(root, row["card_file"]) if row.get("card_file") is not None else None
    return {
        "root": root,
        "scene_id": scene_id,
        "im_id": im_id,
        "obj_id": obj_id,
        "rgb": rgb.numpy(),
        "depth": depth.numpy(),
        "K": K.numpy(),
        "mask": mask,
        # Released v1 recenters the mesh and trimesh recomputes its angle-weighted normals.
        "mesh": _mesh(models, obj_id, recompute_normals=True),
        "model_info": _read_bop_index(_child(models, "models_info.json"))[obj_id],
        "card_file": card_file,
    }
