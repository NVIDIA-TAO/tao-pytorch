# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""DINOv3 data, as the timm release's pretrained config preprocesses: shorter side resized (bicubic) to
``image_size`` and center-cropped to a square, ImageNet normalization. ``image_size`` must be a multiple of the
16-pixel patch. (TAO's wrapper takes ready tensors; this is the release's own evaluation transform.) A training sample
is two augmented views of the image, each through that transform, and its identity
(``tasks.embedding.retrieval.training``).
"""
import torch
import torchvision.transforms.functional as TF
from PIL import Image
from torchvision.transforms import InterpolationMode

from khai_pytorch.ops.components.data_module import DataModule
from khai_pytorch.ops.objectives.embedding_retrieval import collate_views, two_views


class DINOv3DataModule(DataModule):
    """DINOv3 samples: one normalized image for inference; two augmented views and the identity for training."""

    def tensor(self, image):
        """The release's evaluation transform of a PIL ``image``: bicubic resize, square center crop, normalization."""
        size = self.config["image_size"]
        if size % 16:
            raise ValueError("DINOv3 image_size must be a multiple of the 16-pixel patch")
        image = TF.resize(image, size, interpolation=InterpolationMode.BICUBIC)
        return TF.normalize(TF.to_tensor(TF.center_crop(image, size)), self.config["mean"], self.config["std"])

    def load_sample(self, row, image_root):
        """One inference item: ``image``, the row's RGB image through ``tensor`` (3, image_size, image_size)."""
        with Image.open(self.image_path(row, image_root)) as image:
            return {"image": self.tensor(image.convert("RGB"))}

    def load_training_sample(self, row, image_root):
        """Two augmented views of the row's image, each through ``tensor``, and the row's identity."""
        with Image.open(self.image_path(row, image_root)) as image:
            views = two_views(image.convert("RGB"), self.config["train"]["augmentation"])
        return {"views": [self.tensor(view) for view in views], "identity": str(row["identity"])}

    def collate(self, samples):
        """One contrastive batch: the stacked views and their identity labels (``collate_views``)."""
        return collate_views(samples, torch.stack)
