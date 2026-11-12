# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
# Ported for KHAI from NVIDIA TAO PyTorch (nvidia_tao_pytorch/cv/mask2former/utils/helper.py) and fvcore
# (c2_xavier_fill), Apache-2.0. Changes: torchscript/dynamo empty-input handling dropped.
"""Detectron2-style convolution with an attached norm/activation, norm factory and Caffe2 Xavier init."""
import torch
from torch import nn
import torch.nn.functional as F


class Conv2d(nn.Conv2d):
    """``nn.Conv2d`` followed by an optional ``norm`` module and ``activation`` callable (keys ``<name>.norm.*``)."""

    def __init__(self, *args, **kwargs):
        norm = kwargs.pop("norm", None)
        activation = kwargs.pop("activation", None)
        super().__init__(*args, **kwargs)
        self.norm = norm
        self.activation = activation

    def forward(self, x):
        """The convolution, then ``norm`` and ``activation`` when set."""
        x = F.conv2d(x, self.weight, self.bias, self.stride, self.padding, self.dilation, self.groups)
        if self.norm is not None:
            x = self.norm(x)
        if self.activation is not None:
            x = self.activation(x)
        return x


class LayerNorm(nn.Module):
    """LayerNorm over the channels of (B, C, H, W) inputs (``get_norm``'s ``LN``)."""

    def __init__(self, normalized_shape, eps=1e-6):
        super().__init__()
        self.weight = nn.Parameter(torch.ones(normalized_shape))
        self.bias = nn.Parameter(torch.zeros(normalized_shape))
        self.eps = eps
        self.normalized_shape = (normalized_shape,)

    def forward(self, x):
        """``x`` (B, C, H, W) normalized over channels, then scaled and shifted per channel."""
        u = x.mean(1, keepdim=True)
        s = (x - u).pow(2).mean(1, keepdim=True)
        x = (x - u) / torch.sqrt(s + self.eps)
        return self.weight[:, None, None] * x + self.bias[:, None, None]


def get_norm(norm, out_channels):
    """A norm for ``out_channels`` from a name (``BN``, ``SyncBN``, ``GN``, ``LN``) or a factory; None if unset."""
    if not norm:
        return None
    if isinstance(norm, str):
        norm = {"SyncBN": nn.SyncBatchNorm, "BN": nn.BatchNorm2d, "GN": lambda channels: nn.GroupNorm(32, channels),
                "LN": LayerNorm}[norm]
    return norm(out_channels)


def c2_xavier_fill(module):
    """fvcore ``weight_init.c2_xavier_fill``: Caffe2's XavierFill (kaiming uniform, a=1), zero bias."""
    nn.init.kaiming_uniform_(module.weight, a=1)
    if module.bias is not None:
        nn.init.constant_(module.bias, 0)
