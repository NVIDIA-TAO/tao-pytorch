# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""MGD's Swin feature pyramid (the shared ``models/backbones/swin.py``) with image masks, and the DETR joiner."""
import torch
from torch import nn
from torch.nn import functional as F
from khai_pytorch.ops.models.backbones.swin import VARIANTS


class Backbone(nn.Module):
    """A registered Swin feature pyramid that carries the image padding mask down to every output level."""

    def __init__(self, name, pretrained_backbone_path, train_backbone, return_interm_indices, export, activation_checkpoint):
        """Swin ``VARIANTS[name]`` returning stages ``return_interm_indices``, frozen unless ``train_backbone``.

        Raises ``ValueError`` for an unregistered name or a ``pretrained_backbone_path``: only complete MGD
        checkpoints load.
        """
        super().__init__()
        if name not in VARIANTS:
            raise ValueError("KHAI MGD supports the registered Swin backbones only")
        if pretrained_backbone_path:
            raise ValueError("Load a complete MGD checkpoint; partial backbone loading is disabled")
        self.export = export
        self.body = VARIANTS[name](out_indices=return_interm_indices, activation_checkpoint=activation_checkpoint,
                                   freeze_at=None if train_backbone else "all", freeze_norm=False)
        self.num_channels = [self.body.num_features[i] for i in return_interm_indices]

    def forward(self, images):
        """Images (B, 4, H, W), RGB plus the padding mask, -> ``{level: (features, mask at that level)}``.

        With ``export`` the mask is all false (no padding).
        """
        mask = torch.zeros_like(images[:, :1]) if self.export else images[:, 3:4]
        features = self.body.forward_feature_pyramid(images[:, :3])
        return {name: (value, F.interpolate(mask.float(), size=value.shape[-2:]).bool()) for name, value in features.items()}


class Joiner(nn.Sequential):
    """DETR-style joiner around ``Backbone``: its pyramid levels as a list."""

    def __init__(self, backbone):
        super().__init__(backbone)
        self.num_channels = backbone.num_channels

    def forward(self, images):
        """Images -> the backbone's ``(features, mask)`` pairs, one per pyramid level, in level order."""
        return list(self[0](images).values())
