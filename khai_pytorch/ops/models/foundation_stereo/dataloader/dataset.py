# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Stereo pair inputs for FoundationStereo and Fast FoundationStereo."""
from collections.abc import Mapping
from pathlib import Path
from typing import Any

import numpy as np
import torch
from PIL import Image

from khai.op.components.data import child
from khai_pytorch.ops.components.data_module import DataModule

Row = Mapping[str, Any]
PIXEL_RANGE = 255.0


class FoundationStereoDataModule(DataModule):
    """Read a rectified left/right pair (``file_name`` and ``right_file_name``) as normalized float tensors,
    without reading the row's disparity target.
    """

    def right_image_path(self, row: Row, image_root: str | Path) -> Path:
        """The right image file a row names, inside ``image_root``."""
        if "right_file_name" not in row:
            raise ValueError("Stereo rows need file_name (left image) and right_file_name")
        return child(image_root, row["right_file_name"])

    def _image(self, path: Path) -> torch.Tensor:
        """An RGB image as a normalized float32 tensor of shape (1, 3, H, W): ``(pixels / 255 - mean) / std``."""
        with Image.open(path) as image:
            pixels = np.asarray(image.convert("RGB"), dtype=np.float32)
        mean = np.asarray(self.config["mean"], dtype=np.float32)
        std = np.asarray(self.config["std"], dtype=np.float32)
        normalized = (pixels / PIXEL_RANGE - mean) / std
        return torch.from_numpy(np.ascontiguousarray(normalized.transpose(2, 0, 1)))[None]

    def load_sample(self, row: Row, image_root: str | Path) -> dict[str, torch.Tensor]:
        """``{"left", "right"}``: the pair's normalized images, each (1, 3, H, W); ValueError when their sizes differ."""
        left = self._image(self.image_path(row, image_root))
        right = self._image(self.right_image_path(row, image_root))
        if left.shape != right.shape:
            raise ValueError(f"The stereo pair must have equal sizes: {tuple(left.shape[2:])} and {tuple(right.shape[2:])}")
        return {"left": left, "right": right}
