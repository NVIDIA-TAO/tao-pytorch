# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Referring-expression data for Mask Grounding DINO: annotation rows -> model inputs and targets.

Each row is one expression (``mgd.referring`` format): ``file_name``, ``image_id``,
optional ``height``/``width``, and ``grounding`` with the expression and COCO RLE
region masks. Images are resized so the longer side equals ``image_size``,
normalized with ImageNet statistics and padded to a multiple of 32 with a fourth
padding-mask channel.
"""
from collections.abc import Sequence
from dataclasses import dataclass
import json
import math
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image
import torch
from torch.nn import functional as F
from pycocotools import mask as mask_api

from khai_pytorch.ops.components.data_module import DataModule
def child(root, relative):
    """A path inside ``root``; annotation paths may not escape their image directory."""
    root = Path(root).resolve()
    path = (root / relative).resolve()
    if not path.is_relative_to(root):
        raise ValueError("Dataset asset escapes its directory")
    return path


def read_rows(path):
    """The rows of a JSONL manifest; an empty dataset is an error."""
    result = [json.loads(line) for line in Path(path).read_text().splitlines() if line.strip()]
    if not result:
        raise ValueError("The dataset is empty")
    return result


def caption(row):
    """The normalized prompt the model sees: lower case, trailing period replaced by " ."."""
    text = row['grounding']['expression'].strip().lower().rstrip('.') + ' .'
    if not text.strip(' .'):
        raise ValueError("Referring expressions cannot be empty")
    return text


@dataclass(frozen=True)
class Preprocess:
    """How an image becomes the model input: the device, the longer side in pixels and the normalization."""

    device: Any
    image_size: int
    mean: Sequence[float]
    std: Sequence[float]

    @classmethod
    def from_config(cls, config, device):
        """The preprocessing ``config`` sets (``image_size``, ``mean``, ``std``), on ``device``."""
        return cls(device, config['image_size'], config['mean'], config['std'])


def load_annotated_sample(row, image_root, preprocess):
    """``load_sample`` for training and evaluation, which require annotated regions."""
    if row['grounding'].get('regions') is None:
        raise ValueError("Training and evaluation rows require annotated regions")
    return load_sample(row, image_root, preprocess)


def load_sample(row, image_root, preprocess):
    """Return ``(tensor, target, original_masks, resized_size)`` for one expression.

    ``tensor`` is (1, 4, H, W) on the device: the resized, normalized image padded to a multiple of 32 and a padding
    channel (1 on padding). ``target`` holds ``boxes`` (N, 4) normalized (cx, cy, w, h), ``labels`` (zeros), ``masks``
    (N, H, W) in padded input coordinates, ``size`` (resized height, width), ``orig_size``, ``empty``, ``caption``
    and ``cap_list``. ``original_masks`` is (N, height, width) bool at original resolution. A row without
    ``regions`` (inference) loads with empty targets. Raises ``ValueError`` for an image that escapes
    ``image_root``, dimensions that differ from the row, or a region without a nonempty COCO RLE mask.
    """
    device, image_size, mean, std = preprocess.device, preprocess.image_size, preprocess.mean, preprocess.std
    with Image.open(child(image_root, row['file_name'])) as image:
        image = image.convert('RGB')
        width, height = image.size
        if row.get('height', height) != height or row.get('width', width) != width:
            raise ValueError("Annotation dimensions differ from the image")
        scale = image_size / max(width, height)
        resized = image.resize((max(1, round(width * scale)), max(1, round(height * scale))))
        pixels = torch.from_numpy(np.array(resized).copy()).permute(2, 0, 1).float().div(255)
    size = pixels.shape[-2:]
    mean = torch.tensor(mean)[:, None, None]
    std = torch.tensor(std)[:, None, None]
    pixels = (pixels - mean) / std
    # A multiple of 32 allows all pyramid levels to produce valid features.
    padded_h, padded_w = (math.ceil(s / 32) * 32 for s in size)
    tensor = torch.zeros(1, 4, padded_h, padded_w)
    tensor[0, :3, :size[0], :size[1]] = pixels
    tensor[:, 3] = 1
    tensor[:, 3, :size[0], :size[1]] = 0
    masks, boxes = [], []
    regions = row['grounding'].get('regions')
    for region in regions or []:
        encoded = region.get('mask')
        if not isinstance(encoded, dict) or encoded.get('size') != [height, width]:
            raise ValueError("Every region requires a COCO RLE mask at original resolution")
        if isinstance(encoded['counts'], list):
            encoded = mask_api.frPyObjects(encoded, height, width)
        decoded = torch.from_numpy(mask_api.decode(encoded).copy()).bool()
        if decoded.ndim != 2 or decoded.shape != (height, width) or not decoded.any():
            raise ValueError("Region masks must be nonempty two-dimensional masks")
        ys, xs = decoded.nonzero(as_tuple=True)
        x0, x1, y0, y1 = xs.min().item(), xs.max().item() + 1, ys.min().item(), ys.max().item() + 1
        boxes.append([(x0 + x1) / (2 * width), (y0 + y1) / (2 * height), (x1 - x0) / width, (y1 - y0) / height])
        masks.append(decoded)
    originals = torch.stack(masks) if masks else torch.zeros(0, height, width, dtype=torch.bool)
    target_masks = F.interpolate(originals[:, None].float(), size=size, mode='nearest')[:, 0] if masks else torch.zeros(0, *size)
    # Criterion and model receive masks matching the padded image coordinates.
    target_masks = F.pad(target_masks, (0, padded_w - size[1], 0, padded_h - size[0]))
    prompt = caption(row)
    target = {'boxes': torch.tensor(boxes, dtype=torch.float32, device=device).reshape(-1, 4),
              'labels': torch.zeros(len(boxes), dtype=torch.long, device=device),
              'masks': target_masks.to(device), 'size': torch.tensor(size, device=device),
              'orig_size': torch.tensor([height, width], device=device), 'empty': not bool(masks),
              'caption': prompt, 'cap_list': [prompt.rstrip(' .')]}
    return tensor.to(device), target, originals, size


class MgdDataModule(DataModule):
    """KHAI DataModule: training samples require annotations; prediction samples do not."""

    def load_sample(self, row, image_root):
        """The model inputs and targets of one row on the pack's device; a row without regions has empty targets."""
        return load_sample(row, image_root, Preprocess.from_config(self.config, self.pack.device))

    def load_training_sample(self, row, image_root):
        """As ``load_sample``, but the row must have annotated regions."""
        return load_annotated_sample(row, image_root, Preprocess.from_config(self.config, self.pack.device))


class ReferringDataset(torch.utils.data.Dataset):
    """Map-style dataset over annotation rows; items are ``load_annotated_sample`` outputs."""

    def __init__(self, rows, image_root, preprocess):
        self.rows, self.image_root, self.preprocess = list(rows), Path(image_root), preprocess

    @classmethod
    def from_manifest(cls, manifest, image_root, preprocess):
        """A dataset over the rows of the JSONL ``manifest``."""
        return cls(read_rows(manifest), image_root, preprocess)

    def __len__(self):
        """The number of annotation rows."""
        return len(self.rows)

    def __getitem__(self, index):
        """The annotated sample of row ``index``."""
        return load_annotated_sample(self.rows[index], self.image_root, self.preprocess)
