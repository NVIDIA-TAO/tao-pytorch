# SPDX-FileCopyrightText: NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
# Adapted from NVIDIA model utilities; see NOTICE.
"""Model helpers: padded image batches with a mask channel, inverse sigmoid, layer clones, distributed rank."""
import copy
import torch
from torch import nn


def _max_by_axis(the_list):
    """Element-wise maximum of equal-length shape lists (updates and returns the first): the padded batch shape."""
    maxes = the_list[0]
    for sublist in the_list[1:]:
        for index, item in enumerate(sublist):
            maxes[index] = max(maxes[index], item)
    return maxes


def tensor_from_tensor_list(tensor_list, targets):
    """Batch (C, H, W) images of different sizes as one (B, C + 1, H_max, W_max) tensor with a padding channel.

    Only each image's ``target['size']`` region is copied; the last channel is 0 there and 1 elsewhere, which tells
    the transformer the real image extent (padding added by a transform counts as padding). Raises ``ValueError``
    for images that are not 3-D.
    """
    if tensor_list[0].ndim == 3:
        max_size = _max_by_axis([list(img.shape) for img in tensor_list])
        batch_shape = [len(tensor_list)] + max_size
        b, c, h, w = batch_shape
        dtype = tensor_list[0].dtype
        device = tensor_list[0].device
        temp_tensors = torch.zeros((b, c, h, w), dtype=dtype, device=device)
        mask = torch.ones((b, 1, h, w), dtype=dtype, device=device)
        tensors = torch.concat((temp_tensors, mask), 1)
        for img, target, pad_img in zip(tensor_list, targets, tensors):
            # Get original image size before transform-padding
            # If no transform-padding has been applied,
            # then height == img.shape[1] and width == img.shape[2]
            actual_height, actual_width = target['size']
            pad_img[:img.shape[0], :actual_height, :actual_width].copy_(img[:, :actual_height, :actual_width])
            pad_img[c, :actual_height, :actual_width] = 0  # set zeros for mask in non-padded area
    else:
        raise ValueError('Channel size other than 3 is not supported')
    return tensors


def inverse_sigmoid(x, eps=1e-5):
    """Logit of ``x`` clamped to [0, 1]; ``eps`` keeps it finite at 0 and 1."""
    x = x.clamp(min=0, max=1)
    x1 = x.clamp(min=eps)
    x2 = (1 - x).clamp(min=eps)
    return torch.log(x1 / x2)


def _get_clones(module, count, layer_share=False):
    """``ModuleList`` of ``count`` deep copies of ``module``; with ``layer_share``, ``module`` itself repeated."""
    return nn.ModuleList([module if layer_share else copy.deepcopy(module) for _ in range(count)])


def is_dist_avail_and_initialized():
    """Whether ``torch.distributed`` is available and initialized."""
    return torch.distributed.is_available() and torch.distributed.is_initialized()


def get_world_size():
    """The distributed world size, or 1 outside a distributed run."""
    return torch.distributed.get_world_size() if is_dist_avail_and_initialized() else 1


def get_global_rank():
    """This process's global distributed rank, or 0 outside a distributed run."""
    return torch.distributed.get_rank() if is_dist_avail_and_initialized() else 0
