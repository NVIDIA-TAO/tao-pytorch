# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
# Ported for KHAI from NVIDIA TAO PyTorch (nvidia_tao_pytorch/cv/segformer/model/{segformer,
# decode_heads/segformer_head,segformer_utils}.py), Apache-2.0.
# Changes: only the MiT backbone branch is kept; TAO logging/registry/distributed imports removed.
"""SegFormer: MiT encoder + all-MLP decode head producing class logits at 1/4 resolution."""
import torch
import torch.nn as nn
import torch.nn.functional as F

from khai_pytorch.ops.models.backbones import mit

# Encoder output widths per variant (TAO ``build_model`` channels_map).
CHANNELS = {"mit_b0": [32, 64, 160, 256], "mit_b1": [64, 128, 320, 512], "mit_b2": [64, 128, 320, 512],
            "mit_b3": [64, 128, 320, 512], "mit_b4": [64, 128, 320, 512], "mit_b5": [64, 128, 320, 512]}


def resize(input, size=None, scale_factor=None, mode='nearest', align_corners=None):  # pylint: disable=W0622
    """``F.interpolate`` under the name and argument order the ported head uses."""
    return F.interpolate(input, size, scale_factor, mode, align_corners)


class MLP(nn.Module):
    """Per-pixel linear projection of one feature level to ``embed_dim`` (mmseg's ``MLP``)."""

    def __init__(self, input_dim=2048, embed_dim=768):
        super().__init__()
        self.proj = nn.Linear(input_dim, embed_dim)

    def forward(self, x):
        """Features (B, C, H, W) -> token embeddings (B, H*W, embed_dim)."""
        return self.proj(x.flatten(2).transpose(1, 2))


class TAOSegFormerHead(nn.Module):
    """SegFormer's all-MLP decoder: each of the four levels ``in_index`` selects is projected to ``embedding_dim``
    and upsampled to the first level's size; the concatenation is fused (1x1 conv, BN, ReLU) and classified per
    pixel into ``output_nc`` channels. ``feature_strides`` is only checked: one per level, smallest first.
    """

    def __init__(self, in_index=(0, 1, 2, 3), in_channels=(64, 128, 320, 512), embedding_dim=768, output_nc=2,
                 feature_strides=(4, 8, 16, 32)):
        super().__init__()
        assert len(feature_strides) == len(in_channels), "One feature stride per input level"
        assert min(feature_strides) == feature_strides[0], "The first level must have the smallest stride"
        self.in_index, self.in_channels, self.embedding_dim, self.output_nc = list(in_index), list(in_channels), embedding_dim, output_nc
        c1, c2, c3, c4 = self.in_channels
        self.linear_c4 = MLP(input_dim=c4, embed_dim=embedding_dim)
        self.linear_c3 = MLP(input_dim=c3, embed_dim=embedding_dim)
        self.linear_c2 = MLP(input_dim=c2, embed_dim=embedding_dim)
        self.linear_c1 = MLP(input_dim=c1, embed_dim=embedding_dim)
        self.linear_fuse = nn.Sequential(
            nn.Conv2d(in_channels=embedding_dim * 4, out_channels=embedding_dim, kernel_size=1, bias=True),
            nn.BatchNorm2d(embedding_dim),
            nn.ReLU(inplace=True),
        )
        self.dropout = nn.Dropout2d(p=0.1)  # As in mmseg's base decoder.
        self.linear_pred = nn.Conv2d(embedding_dim, output_nc, kernel_size=1)

    def forward(self, inputs):
        """Four feature levels -> logits (B, output_nc, h, w) at the first level's size: embed, upsample, fuse."""
        c1, c2, c3, c4 = [inputs[i] for i in self.in_index]
        n = c4.shape[0]
        _c4 = self.linear_c4(c4).permute(0, 2, 1).reshape(n, -1, c4.shape[2], c4.shape[3])
        _c4 = resize(_c4, size=c1.size()[2:], mode='bilinear', align_corners=False)
        _c3 = self.linear_c3(c3).permute(0, 2, 1).reshape(n, -1, c3.shape[2], c3.shape[3])
        _c3 = resize(_c3, size=c1.size()[2:], mode='bilinear', align_corners=False)
        _c2 = self.linear_c2(c2).permute(0, 2, 1).reshape(n, -1, c2.shape[2], c2.shape[3])
        _c2 = resize(_c2, size=c1.size()[2:], mode='bilinear', align_corners=False)
        _c1 = self.linear_c1(c1).permute(0, 2, 1).reshape(n, -1, c1.shape[2], c1.shape[3])
        _c = self.linear_fuse(torch.cat([_c4, _c3, _c2, _c1], dim=1))
        return self.linear_pred(self.dropout(_c))


class SegFormer(nn.Module):
    """MiT backbone ``model`` (``mit_b0``..``mit_b5``, else NotImplementedError) + ``TAOSegFormerHead`` of width
    ``embed_dim`` and ``output_nc`` classes; ``freeze_backbone`` freezes every MiT parameter.
    """

    def __init__(self, output_nc=2, embed_dim=256, model="mit_b0", img_size=512, feature_strides=(4, 8, 16, 32),
                 in_index=(0, 1, 2, 3), freeze_backbone=False):
        super().__init__()
        if model not in CHANNELS:
            raise NotImplementedError(f"Backbone {model} is not supported; choose one of {sorted(CHANNELS)}")
        self.model_name, self.in_channels = model, CHANNELS[model]
        self.backbone = getattr(mit, model)(num_classes=0, img_size=img_size, freeze_at="all" if freeze_backbone else None)
        self.decoder = TAOSegFormerHead(in_index=in_index, in_channels=self.in_channels, embedding_dim=embed_dim,
                                        output_nc=output_nc, feature_strides=feature_strides)

    def forward(self, x):
        """Images (B, 3, H, W) -> class logits (B, num_classes, H/4, W/4)."""
        return self.decoder(self.backbone.forward_feature_pyramid(x))
