# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
# Modified for KHAI: standalone imports and runtime, 2026. See LICENSE and NOTICE.
# Copyright (c) 2024, NVIDIA CORPORATION.  All rights reserved.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""Mask-branch helpers: dynamic conv parameters, the mask head, padded batches and mask losses."""

from typing import Optional, List

import torch
from torch import Tensor
from torch import nn
import torch.nn.functional as F
import torchvision

from khai_pytorch.ops.models.mask_grounding_dino.utils.helpers import _max_by_axis


def parse_dynamic_params(params, channels, weight_nums, bias_nums):
    """Split generated parameters (num_insts, sum(weight_nums) + sum(bias_nums)) into grouped 1x1 conv layers.

    Returns ``(weights, biases)`` lists: ``channels`` outputs per instance and layer, one for the last layer.
    """
    assert params.dim() == 2
    assert len(weight_nums) == len(bias_nums)
    assert params.size(1) == sum(weight_nums) + sum(bias_nums)

    num_insts = params.size(0)
    num_layers = len(weight_nums)

    params_splits = list(torch.split_with_sizes(params, weight_nums + bias_nums, dim=1))

    weight_splits = params_splits[:num_layers]  # list of [bs*nq, cin*cout]
    bias_splits = params_splits[num_layers:]

    for index in range(num_layers):
        if index < num_layers - 1:
            # out_channels x in_channels x 1 x 1
            weight_splits[index] = weight_splits[index].reshape(num_insts * channels, -1, 1, 1)
            bias_splits[index] = bias_splits[index].reshape(num_insts * channels)
        else:
            # out_channels x in_channels x 1 x 1
            weight_splits[index] = weight_splits[index].reshape(num_insts * 1, -1, 1, 1)
            bias_splits[index] = bias_splits[index].reshape(num_insts)

    return weight_splits, bias_splits


def aligned_bilinear(tensor, factor):
    """Upsample (N, C, H, W) by the integer ``factor``: corner-aligned bilinear, shifted to align pixels (CondInst)."""
    assert tensor.dim() == 4
    assert factor >= 1
    assert int(factor) == factor

    if factor == 1:
        return tensor

    h, w = tensor.size()[2:]
    tensor = F.pad(tensor, pad=(0, 1, 0, 1), mode="replicate")
    oh = factor * h + 1
    ow = factor * w + 1
    tensor = F.interpolate(
        tensor, size=(oh, ow),
        mode='bilinear',
        align_corners=True
    )
    tensor = F.pad(
        tensor, pad=(factor // 2, 0, factor // 2, 0),
        mode="replicate"
    )

    return tensor[:, :, :oh - 1, :ow - 1]


def compute_locations(h, w, device, stride=1):
    """Pixel coordinates (x, y) of the cell centres of an ``h`` x ``w`` grid with ``stride``: (h * w, 2)."""
    shifts_x = torch.arange(
        0, w * stride, step=stride,
        dtype=torch.float32, device=device)

    shifts_y = torch.arange(
        0, h * stride, step=stride,
        dtype=torch.float32, device=device)

    shift_y, shift_x = torch.meshgrid(shifts_y, shifts_x)
    shift_x = shift_x.reshape(-1)
    shift_y = shift_y.reshape(-1)
    locations = torch.stack((shift_x, shift_y), dim=1) + stride // 2
    return locations


class MaskHeadConv(nn.Module):
    """FPN-style convolutional head that fuses three feature levels into stride-8 mask features (no normalization).

    ``fused_x`` (``dim // 32`` channels) feeds the dynamic mask convolutions and ``fused_x_fpn`` (``context_dim``
    channels) is ReLA's ``mask_features``; with ``use_raft`` the head also predicts convex upsampling weights.
    """

    def __init__(self, dim, fpn_dims, context_dim, use_raft=False, up_rate=4):
        """``dim`` input channels, ``fpn_dims`` optional extra FPN inputs (None in MGD), ``context_dim`` fused width."""
        super().__init__()
        self.use_raft = use_raft
        if use_raft:
            self.out_stride = up_rate
        else:
            self.out_stride = 2  # original value is 8 (compared with 4x downsampled mask, here should be 2)
        self.up_rate = up_rate
        inter_dims = [dim, context_dim, context_dim, context_dim, context_dim, context_dim]

        # used after upsampling to reduce dimention of fused features!
        self.lay1 = torch.nn.Conv2d(dim, dim // 4, 3, padding=1)
        self.lay2 = torch.nn.Conv2d(dim // 4, dim // 32, 3, padding=1)

        self.lay3 = torch.nn.Conv2d(inter_dims[1], inter_dims[2], 3, padding=1)
        self.lay4 = torch.nn.Conv2d(inter_dims[2], inter_dims[3], 3, padding=1)
        self.jia_dcn = torch.nn.Conv2d(inter_dims[3], inter_dims[4], 3, padding=1)
        self.dim = dim

        if fpn_dims is not None:
            self.adapter1 = torch.nn.Conv2d(fpn_dims[0], inter_dims[1], 1)
            self.adapter2 = torch.nn.Conv2d(fpn_dims[1], inter_dims[2], 1)
            self.adapter3 = torch.nn.Conv2d(fpn_dims[2], inter_dims[3], 1)

        for name, m in self.named_modules():
            if name == "conv_offset":
                nn.init.constant_(m.weight, 0)
                nn.init.constant_(m.bias, 0)
            else:
                if isinstance(m, nn.Conv2d):
                    nn.init.kaiming_uniform_(m.weight, a=1)
                    nn.init.constant_(m.bias, 0)
        if self.use_raft:
            self.up_mask_layer = nn.Sequential(
                nn.Conv2d(context_dim, context_dim, 3, padding=1),
                nn.ReLU(inplace=True),
                nn.Conv2d(context_dim, self.up_rate * self.up_rate * 9, 1, padding=0))

    def _expand(self, tensor, length: int):
        """Repeat each batch item ``length`` times: (B, C, H, W) -> (B * length, C, H, W)."""
        return tensor.unsqueeze(1).repeat(1, int(length), 1, 1, 1).flatten(0, 1)

    def forward(self, x, fpns):
        """``x``: three (B, dim, h, w) levels, finest first -> ``{'fused_x', 'fused_x_fpn'}`` (and ``'up_masks'``)."""
        if fpns is not None:
            cur_fpn = self.adapter1(fpns[0])
            if cur_fpn.size(0) != x[-1].size(0):
                cur_fpn = self._expand(cur_fpn, x[-1].size(0) // cur_fpn.size(0))  # not used
            fused_x = (cur_fpn + x[-1]) / 2
        else:
            fused_x = x[-1]
        fused_x = self.lay3(fused_x)
        fused_x = F.relu(fused_x)

        if fpns is not None:
            cur_fpn = self.adapter2(fpns[1])
            if cur_fpn.size(0) != x[-2].size(0):
                cur_fpn = self._expand(cur_fpn, x[-2].size(0) // cur_fpn.size(0))  # not used
            fused_x = (cur_fpn + x[-2]) / 2 + F.interpolate(fused_x, size=cur_fpn.shape[-2:], mode="nearest")
        else:
            fused_x = x[-2] + F.interpolate(fused_x, size=x[-2].shape[-2:], mode="nearest")
        fused_x = self.lay4(fused_x)
        fused_x = F.relu(fused_x)

        if fpns is not None:
            cur_fpn = self.adapter3(fpns[2])
            if cur_fpn.size(0) != x[-3].size(0):
                cur_fpn = self._expand(cur_fpn, x[-3].size(0) // cur_fpn.size(0))  # not used
            fused_x = (cur_fpn + x[-3]) / 2 + F.interpolate(fused_x, size=cur_fpn.shape[-2:], mode="nearest")
        else:
            fused_x = x[-3] + F.interpolate(fused_x, size=x[-3].shape[-2:], mode="nearest")
        # dcn for the last layer
        fused_x = self.jia_dcn(fused_x)
        fused_x_fpn = F.relu(fused_x)

        fused_x = self.lay1(fused_x_fpn)
        fused_x = F.relu(fused_x)
        fused_x = self.lay2(fused_x)
        fused_x = F.relu(fused_x)

        outputs = {
            'fused_x': fused_x,
            'fused_x_fpn': fused_x_fpn
        }
        if self.use_raft:
            up_masks = self.up_mask_layer(fused_x_fpn)  # weights used for upsampling the coarse mask predictions
            outputs['up_masks'] = up_masks
        return outputs


class NestedTensor(object):
    """A padded image batch ``tensors`` with its padding ``mask`` (true on padding)."""

    def __init__(self, tensors, mask: Optional[Tensor]):
        """``mask='auto'`` builds an all-false mask; it raises ``ValueError`` unless ``tensors`` is 3-D or 4-D."""
        self.tensors = tensors
        self.mask = mask
        if mask == 'auto':
            self.mask = torch.zeros_like(tensors).to(tensors.device)
            if self.mask.dim() == 3:
                self.mask = self.mask.sum(0).to(bool)
            elif self.mask.dim() == 4:
                self.mask = self.mask.sum(1).to(bool)
            else:
                raise ValueError("tensors dim must be 3 or 4 but {}({})".format(self.tensors.dim(), self.tensors.shape))

    def imgsize(self):
        """Per image, the unpadded ``[height, width]`` read from the mask."""
        res = []
        for i in range(self.tensors.shape[0]):
            mask = self.mask[i]
            maxH = (~mask).sum(0).max()
            maxW = (~mask).sum(1).max()
            res.append(torch.Tensor([maxH, maxW]))
        return res

    def to(self, device):
        """A copy on ``device``."""
        cast_tensor = self.tensors.to(device)
        mask = self.mask
        if mask is not None:
            assert mask is not None
            cast_mask = mask.to(device)
        else:
            cast_mask = None
        return NestedTensor(cast_tensor, cast_mask)

    @property
    def device(self):
        """Get device."""
        return self.tensors.device

    def decompose(self):
        """Decompose image and mask tensors."""
        return self.tensors, self.mask

    def __repr__(self):
        """The tensors' ``str``; the mask is omitted."""
        return str(self.tensors)

    @property
    def shape(self):
        """Get tensor shapes."""
        return {
            'tensors.shape': self.tensors.shape,
            'mask.shape': self.mask.shape
        }


@torch.jit.unused
def _onnx_nested_tensor_from_tensor_list(tensor_list: List[Tensor]) -> NestedTensor:
    """``nested_tensor_from_tensor_list`` that ONNX tracing supports: ``F.pad`` instead of slice copies."""
    max_size = []
    for i in range(tensor_list[0].dim()):
        max_size_i = torch.max(torch.stack([img.shape[i] for img in tensor_list]).to(torch.float32)).to(torch.int64)
        max_size.append(max_size_i)
    max_size = tuple(max_size)

    # work around for
    # pad_img[: img.shape[0], : img.shape[1], : img.shape[2]].copy_(img)
    # m[: img.shape[1], :img.shape[2]] = False
    # which is not yet supported in onnx
    padded_imgs = []
    padded_masks = []
    for img in tensor_list:
        padding = [(s1 - s2) for s1, s2 in zip(max_size, tuple(img.shape))]
        padded_img = torch.nn.functional.pad(img, (0, padding[2], 0, padding[1], 0, padding[0]))
        padded_imgs.append(padded_img)

        m = torch.zeros_like(img[0], dtype=torch.int, device=img.device)
        padded_mask = torch.nn.functional.pad(m, (0, padding[2], 0, padding[1]), "constant", 1)
        padded_masks.append(padded_mask.to(torch.bool))

    tensor = torch.stack(padded_imgs)
    mask = torch.stack(padded_masks)

    return NestedTensor(tensor, mask=mask)


def nested_tensor_from_tensor_list(tensor_list: List[Tensor], size_divisibility=1, split=False):
    """Pad (C, H, W) tensors into a ``NestedTensor``: zero-padded (B, C, H, W) and a (B, H, W) mask true on padding.

    Height and width round up to ``size_divisibility``; ``split`` first splits each tensor into 3-channel images.
    Raises ``ValueError`` for tensors that are not 3-D.
    """
    if split:
        tensor_list = [tensor.split(3, dim=0) for tensor in tensor_list]
        tensor_list = [item for sublist in tensor_list for item in sublist]
    # TODO make this more general
    if tensor_list[0].ndim == 3:
        if torchvision._is_tracing():
            # nested_tensor_from_tensor_list() does not export well to ONNX
            # call _onnx_nested_tensor_from_tensor_list() instead
            return _onnx_nested_tensor_from_tensor_list(tensor_list)

        max_size = _max_by_axis([list(img.shape) for img in tensor_list])

        if size_divisibility > 1:
            stride = size_divisibility
            # the last two dims are H,W, both subject to divisibility requirement
            max_size[-2] = (max_size[-2] + (stride - 1)) // stride * stride
            max_size[-1] = (max_size[-1] + (stride - 1)) // stride * stride

        batch_shape = [len(tensor_list)] + max_size
        b, _, h, w = batch_shape
        dtype = tensor_list[0].dtype
        device = tensor_list[0].device
        tensor = torch.zeros(batch_shape, dtype=dtype, device=device)
        mask = torch.ones((b, h, w), dtype=torch.bool, device=device)
        for img, pad_img, m in zip(tensor_list, tensor, mask):
            pad_img[: img.shape[0], : img.shape[1], : img.shape[2]].copy_(img)
            m[: img.shape[1], :img.shape[2]] = False
    else:
        raise ValueError('not supported')
    return NestedTensor(tensor, mask)


def dice_loss(inputs, targets, num_boxes):
    """Smoothed dice loss of mask logits ``inputs`` against ``targets`` (N, ...), summed, divided by ``num_boxes``."""
    inputs = inputs.sigmoid()
    inputs = inputs.flatten(1)
    numerator = 2 * (inputs * targets).sum(1)
    denominator = inputs.sum(-1) + targets.sum(-1)
    loss = 1 - (numerator + 1) / (denominator + 1)
    return loss.sum() / num_boxes


def sigmoid_focal_loss(inputs, targets, num_boxes, alpha: float = 0.25, gamma: float = 2):
    """RetinaNet focal loss (https://arxiv.org/abs/1708.02002) of logits ``inputs`` against binary ``targets``.

    ``alpha`` weights positives against negatives (negative: no weighting) and ``gamma`` focuses on hard examples.
    Returns the loss averaged over dim 1, summed and divided by ``num_boxes``.
    """
    prob = inputs.sigmoid()
    ce_loss = F.binary_cross_entropy_with_logits(inputs, targets, reduction="none")
    p_t = prob * targets + (1 - prob) * (1 - targets)
    loss = ce_loss * ((1 - p_t) ** gamma)

    if alpha >= 0:
        alpha_t = alpha * targets + (1 - alpha) * (1 - targets)
        loss = alpha_t * loss
    # loss (bs, num_query, C)
    return loss.mean(1).sum() / num_boxes
