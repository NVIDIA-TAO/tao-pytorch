# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""OneFormer data for ``semantic.class-mask`` rows (``file_name`` and a class-id ``target`` raster).

Inference follows the original OneFormer/detectron2 test protocol (and the Hugging Face processor of the released
checkpoints): shorter side resized to ``dataset.test_min_size`` with the longer side capped at
``dataset.test_max_size`` (bilinear), ImageNet normalization, zero padding to a multiple of 32.

Training builds, per image, one binary mask per present class, the class's output channel, the task token ids for
"the task is semantic" and the contrastive text prompts ("a photo with a {class}" per present class, then
"a semantic photo"), as TAO's semantic dataset mapper does. Augmentation: random shorter-side scale in
``[min_scale, max_scale] x train_crop_size`` (longer side capped at ``max_size_factor`` x the crop), random
``train_crop_size`` square crop (padded with ignore if smaller), horizontal flip. TAO's colour/blur/rotation/erasing
augmentations and its COCO-panoptic input format are not ported.
"""
import random

import numpy as np
from PIL import Image
import torch
import torchvision.transforms.functional as TF

from khai_pytorch.ops.components.data_module import DataModule
from khai_pytorch.ops.models.oneformer.model import class_ids
from khai_pytorch.ops.models.oneformer.model.tokenizer import Tokenizer
from khai.op.tasks.common import load_array

TASK_TEXT = "the task is semantic"
SIZE_DIVISIBILITY = 32
CHANNEL_IGNORE = 255


def shortest_edge_size(height, width, short, max_size):
    """detectron2 ``ResizeShortestEdge.get_output_shape``: the rounded (height, width) with the shorter side at
    ``short`` and the longer side capped at ``max_size``.
    """
    scale = short / min(height, width)
    new_h, new_w = (short, scale * width) if height < width else (scale * height, short)
    if max(new_h, new_w) > max_size:
        factor = max_size / max(new_h, new_w)
        new_h, new_w = new_h * factor, new_w * factor
    return int(new_h + 0.5), int(new_w + 0.5)


def pad_to(tensor, height, width, value=0):
    """``tensor`` padded at the bottom and right to ``height`` x ``width`` with ``value``."""
    return torch.nn.functional.pad(tensor, (0, width - tensor.shape[-1], 0, height - tensor.shape[-2]), value=value)


class OneFormerDataModule(DataModule):
    """OneFormer samples: test-protocol images with task ids, or augmented crops with mask and text targets."""

    _tokenizer = None

    @property
    def tokenizer(self):
        """The CLIP ``Tokenizer`` of config ``tokenizer`` and ``task_padding``, created on first use."""
        if self._tokenizer is None:
            self._tokenizer = Tokenizer(self.config.get("tokenizer"), self.config.get("task_padding", "zero"))
        return self._tokenizer

    def normalize(self, image):
        """A PIL ``image`` as a tensor normalized with ``dataset.pixel_mean`` and ``dataset.pixel_std``."""
        dataset = self.config["dataset"]
        return TF.normalize(TF.to_tensor(image), dataset["pixel_mean"], dataset["pixel_std"])

    def task_ids(self):
        """The token ids of "the task is semantic", ``dataset.task_seq_len`` long."""
        return self.tokenizer(TASK_TEXT, self.config["dataset"]["task_seq_len"])

    def load_training_sample(self, row, image_root):
        """The row's image and target as one augmented training sample (``training_sample``)."""
        with Image.open(self.image_path(row, image_root)) as image:
            image = image.convert("RGB")
        return self.training_sample(row, image, image_root)

    def load_sample(self, row, image_root):
        """One inference item: ``image`` (3, H, W) by the test protocol, zero-padded to multiples of 32;
        ``resized_size`` and ``original_size`` (height, width); ``task`` (task_seq_len,) token ids.
        """
        with Image.open(self.image_path(row, image_root)) as image:
            image = image.convert("RGB")
        dataset = self.config["dataset"]
        height, width = shortest_edge_size(image.height, image.width, dataset["test_min_size"], dataset["test_max_size"])
        tensor = self.normalize(image.resize((width, height), Image.BILINEAR))
        padded = [-(-size // SIZE_DIVISIBILITY) * SIZE_DIVISIBILITY for size in (height, width)]
        return {"image": pad_to(tensor, *padded), "resized_size": (height, width),
                "original_size": (image.height, image.width), "task": self.task_ids()}

    def channel_label(self, row, image_root, size):
        """The row's class-id ``target`` as a PIL label of output channels (``CHANNEL_IGNORE`` for the ignore value),
        as the SegFormer pack builds it. ValueError when the target is not ``size`` (height, width), holds ids outside
        ``task_options.class_ids`` (and the ignore value), or there are more than 255 classes.
        """
        ids, ignore = class_ids(self.config), self.config.get("task_options", {}).get("ignore_index", 255)
        if len(ids) > CHANNEL_IGNORE:
            raise ValueError(f"OneFormer training supports at most {CHANNEL_IGNORE} classes")
        target = load_array(row["target"], image_root)
        if target.shape != size:
            raise ValueError("Semantic target must match the image resolution")
        if np.isin(target, [*ids, ignore], invert=True).any():
            raise ValueError("Semantic target has class ids outside task_options.class_ids")
        lookup = np.full(max(int(target.max()), ignore, max(ids)) + 1, CHANNEL_IGNORE, dtype=np.uint8)
        for index, value in enumerate(ids):
            lookup[value] = index
        return Image.fromarray(lookup[target.astype(np.int64)])

    def training_sample(self, row, image, image_root):
        """One augmented sample of crop size S = ``train_crop_size``: ``image`` (3, S, S), ``labels`` (K,) the present
        channels in ascending order, ``masks`` (K, S, S) bool, ``task`` (task_seq_len,) and ``texts``
        (``text_count``, max_seq_len) prompt ids.

        Random shorter-side scale, square crop (image zeros and label ignore outside the image), horizontal flip.
        """
        dataset = self.config["dataset"]
        crop = dataset["train_crop_size"]
        label = self.channel_label(row, image_root, (image.height, image.width))
        short = int(crop * random.uniform(dataset["min_scale"], dataset["max_scale"]))
        height, width = shortest_edge_size(image.height, image.width, max(short, 1), dataset["max_size_factor"] * crop)
        image, label = image.resize((width, height), Image.BILINEAR), label.resize((width, height), Image.NEAREST)
        top, left = random.randint(0, max(height - crop, 0)), random.randint(0, max(width - crop, 0))
        image, label = image.crop((left, top, left + crop, top + crop)), label.crop((left, top, left + crop, top + crop))
        tensor = self.normalize(image)
        target = torch.from_numpy(np.array(label, dtype=np.int64))
        visible = (min(crop, height - top), min(crop, width - left))  # PIL pads crops beyond the image with 0.
        tensor[:, visible[0]:, :], tensor[:, :, visible[1]:] = 0, 0
        target[visible[0]:, :], target[:, visible[1]:] = CHANNEL_IGNORE, CHANNEL_IGNORE
        if random.random() < dataset["hflip_probability"]:
            tensor, target = tensor.flip(-1), target.flip(-1)
        channels = [int(c) for c in torch.unique(target) if int(c) != CHANNEL_IGNORE]
        masks = torch.stack([target == c for c in channels]) if channels else torch.zeros((0, crop, crop), dtype=torch.bool)
        names = self.config.get("class_names") or [f"class {i}" for i in range(self.config["model"]["sem_seg_head"]["num_classes"])]
        texts = ["a semantic photo"] * self.text_count()
        for position, channel in enumerate(channels[:len(texts)]):  # Channels ascend, as TAO walks class_names.
            texts[position] = f"a photo with a {names[channel]}"
        length = dataset["max_seq_len"]
        return {"image": tensor, "labels": torch.tensor(channels, dtype=torch.int64), "masks": masks,
                "task": self.task_ids(), "texts": self.tokenizer.batch(texts, length)}

    def text_count(self):
        """Text prompts per image: the object queries minus the learned context tokens (``n_ctx``)."""
        model = self.config["model"]
        return model["one_former"]["num_object_queries"] - model["text_encoder"]["n_ctx"]

    def collate(self, samples):
        """Images, task ids and text ids stacked into a batch; targets stay a per-image list of labels and masks."""
        return {"image": torch.stack([s["image"] for s in samples]), "task": torch.stack([s["task"] for s in samples]),
                "texts": torch.stack([s["texts"] for s in samples]),
                "targets": [{"labels": s["labels"], "masks": s["masks"]} for s in samples]}
