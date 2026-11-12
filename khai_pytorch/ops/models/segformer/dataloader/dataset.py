# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
# Augmentation ported for KHAI from NVIDIA TAO PyTorch (nvidia_tao_pytorch/cv/segformer/dataloader/augmentation.py),
# Apache-2.0. Changes: one image + one label per call, configuration from a plain dict.
"""SegFormer data: images squashed to ``img_size`` x ``img_size`` (as TAO does), class-id masks as labels.

Rows follow ``semantic.class-mask``: ``file_name`` and a ``target`` raster of class ids (ignore 255).
Class ids map to output channels through ``task_options.class_ids``.
"""
import random

import numpy as np
from PIL import Image, ImageFilter
import torch
import torchvision.transforms.functional as TF
from torchvision import transforms

from khai_pytorch.ops.components.data_module import DataModule
from khai_pytorch.ops.models.segformer.model import class_ids
from khai.op.tasks.common import load_array

# Training labels hold output channels; every pixel outside the class vocabulary (the dataset's
# ignore value included) becomes this index, whatever ``task_options.ignore_index`` is.
CHANNEL_IGNORE = 255


def pil_crop(image, box, cropsize, default_value):
    """A ``cropsize`` square of ``default_value`` with the ``box`` region of ``image`` copied in."""
    img = np.array(image)
    shape = (cropsize, cropsize, img.shape[2]) if img.ndim == 3 else (cropsize, cropsize)
    cont = np.ones(shape, img.dtype) * default_value
    cont[box[0]:box[1], box[2]:box[3]] = img[box[4]:box[5], box[6]:box[7]]
    return Image.fromarray(cont)


def get_random_crop_box(imgsize, cropsize):
    """A random ``cropsize`` crop for an image of ``imgsize``: canvas and image bounds, as ``pil_crop`` takes them.

    A side longer than the crop is cut at random; a shorter one is placed at random on the canvas. ``imgsize`` is read
    as (height, width) although ``augment`` passes PIL's (width, height); harmless, as its images are square.
    """
    h, w = imgsize
    ch, cw = min(cropsize, h), min(cropsize, w)
    w_space, h_space = w - cropsize, h - cropsize
    cont_left, img_left = (0, random.randrange(w_space + 1)) if w_space > 0 else (random.randrange(-w_space + 1), 0)
    cont_top, img_top = (0, random.randrange(h_space + 1)) if h_space > 0 else (random.randrange(-h_space + 1), 0)
    return cont_top, cont_top + ch, cont_left, cont_left + cw, img_top, img_top + ch, img_left, img_left + cw


def pil_rescale(img, scale, order):
    """``img`` resized by ``scale`` (bicubic for ``order`` 3, else nearest).

    As in TAO, PIL's (width, height) size is read as (height, width), so a non-square image would come back with its
    sides swapped; harmless because ``augment`` passes square images.
    """
    height, width = img.size
    size = (int(np.round(height * scale)), int(np.round(width * scale)))
    if size == img.size:
        return img
    return img.resize(size[::-1], Image.BICUBIC if order == 3 else Image.NEAREST)


def augment(image, label, size, options):
    """TAO's training augmentation sequence for one image (PIL RGB, size x size) and its label (PIL L), in that
    order: flips, rotation, random resized crop, scale-and-crop (label padded with ``CHANNEL_IGNORE``), blur, colour
    jitter. ``options`` is the configuration's ``augmentation`` block; the result stays size x size.
    """
    flip = options["random_flip"]
    if flip["enable"]:
        if random.random() > 1 - flip["hflip_probability"]:
            image, label = TF.hflip(image), TF.hflip(label)
        if random.random() > 1 - flip["vflip_probability"]:
            image, label = TF.vflip(image), TF.vflip(label)
    rotate = options["random_rotate"]
    if rotate["enable"] and random.random() > 1 - rotate["rotate_probability"]:
        angle = random.choice(rotate["angle_list"])
        image, label = TF.rotate(image, angle), TF.rotate(label, angle)
    if options["with_random_crop"] and random.random() > 0:
        i, j, h, w = transforms.RandomResizedCrop(size=size).get_params(img=image, scale=tuple(options["random_crop_scale"]), ratio=(1, 1))
        image = TF.resized_crop(image, i, j, h, w, size=(size, size), interpolation=TF.InterpolationMode.BICUBIC)
        label = TF.resized_crop(label, i, j, h, w, size=(size, size), interpolation=TF.InterpolationMode.NEAREST)
    crop = options["with_scale_random_crop"]
    if crop["enable"]:
        low, high = crop["scale_range"]
        scale = low + random.random() * (high - low)
        image, label = pil_rescale(image, scale, 3), pil_rescale(label, scale, 0)
        box = get_random_crop_box(imgsize=image.size, cropsize=size)
        image, label = pil_crop(image, box, size, 0), pil_crop(label, box, size, CHANNEL_IGNORE)
    if options["with_random_blur"] and random.random() > 0:
        image = image.filter(ImageFilter.GaussianBlur(radius=random.random()))
    color = options["random_color"]
    if color["enable"]:  # TAO applies the jitter whenever enabled (its color_probability is unused).
        image = transforms.ColorJitter(color["brightness"], color["contrast"], color["saturation"], color["hue"])(image)
    return image, label


class SegFormerDataModule(DataModule):
    """SegFormer samples: the image squashed to ``img_size`` and normalized; training adds the augmented label."""

    def _normalize(self, image):
        return TF.normalize(TF.to_tensor(image), mean=self.config["mean"], std=self.config["std"])

    def _resized_image(self, row, image_root):
        """The row's RGB image squashed to ``img_size`` x ``img_size`` (bicubic) and its original (height, width)."""
        size = self.config["img_size"]
        with Image.open(self.image_path(row, image_root)) as image:
            image = image.convert("RGB")
            original = (image.height, image.width)
            return (image.resize((size, size), Image.BICUBIC) if image.size != (size, size) else image.copy()), original

    def load_sample(self, row, image_root):
        """One inference item: ``image`` (3, img_size, img_size), squashed and normalized, and ``original_size``
        (height, width).
        """
        resized, original = self._resized_image(row, image_root)
        return {"image": self._normalize(resized), "original_size": original}

    def load_training_sample(self, row, image_root):
        """The augmented, normalized image and its (1, img_size, img_size) uint8 label of output channels
        (``CHANNEL_IGNORE`` elsewhere). ValueError when the target's size differs from the image's, it holds ids outside
        ``task_options.class_ids`` (and the ignore value), or there are more than 255 classes.
        """
        size = self.config["img_size"]
        resized, original = self._resized_image(row, image_root)
        # Class ids -> output channels; the dataset's ignore value -> CHANNEL_IGNORE.
        ids, ignore = class_ids(self.config), self.config.get("task_options", {}).get("ignore_index", 255)
        if len(ids) > CHANNEL_IGNORE:
            raise ValueError(f"SegFormer training supports at most {CHANNEL_IGNORE} classes")
        target = load_array(row["target"], image_root)
        if target.shape != original:
            raise ValueError("Semantic target must match the image resolution")
        lookup = np.full(max(int(target.max()), ignore, max(ids)) + 1, CHANNEL_IGNORE, dtype=np.uint8)
        for index, value in enumerate(ids):
            lookup[value] = index
        if np.isin(target, [*ids, ignore], invert=True).any():
            raise ValueError("Semantic target has class ids outside task_options.class_ids")
        label = Image.fromarray(lookup[target.astype(np.int64)])
        label = label.resize((size, size), Image.NEAREST) if label.size != (size, size) else label
        options = self.config["augmentation"]   # khai catalog: models/segformer.yaml defaults.augmentation
        resized, label = augment(resized, label, size, options)
        return {"image": self._normalize(resized), "label": torch.from_numpy(np.array(label, np.uint8)).unsqueeze(0)}

    def collate(self, samples):
        """Training samples stacked into one batch: ``image`` (B, 3, S, S) and ``label`` (B, 1, S, S)."""
        return {"image": torch.stack([s["image"] for s in samples]), "label": torch.stack([s["label"] for s in samples])}
