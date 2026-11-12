# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Multi-scale deformable attention using standard differentiable PyTorch operations.

Parameter names match MGD. No compiled extension or external model checkout is
loaded. CUDA grid_sample backward can be nondeterministic; do not claim exact
training reproducibility. Float32 sampling keeps mixed-precision support portable.
"""
import math
import torch
from torch import nn
from torch.nn import functional as F


class GDINOMultiScaleDeformableAttention(nn.Module):
    """Multi-scale deformable attention over the flattened feature levels, sampled with ``grid_sample``."""

    def __init__(self, embed_dim=256, num_heads=8, num_levels=4, num_points=4, img2col_step=64, batch_first=False):
        """Raise ``ValueError`` unless ``num_heads`` divides ``embed_dim``; ``img2col_step`` is accepted and unused."""
        super().__init__()
        if embed_dim % num_heads:
            raise ValueError("embed_dim must divide num_heads")
        self.embed_dim, self.num_heads, self.num_levels, self.num_points = embed_dim, num_heads, num_levels, num_points
        self.batch_first = batch_first
        self.sampling_offsets = nn.Linear(embed_dim, num_heads * num_levels * num_points * 2)
        self.attention_weights = nn.Linear(embed_dim, num_heads * num_levels * num_points)
        self.value_proj = nn.Linear(embed_dim, embed_dim)
        self.output_proj = nn.Linear(embed_dim, embed_dim)
        self.init_weights()

    def init_weights(self):
        """Deformable DETR's initialization: sampling offsets start along one direction per head, farther for each
        point; attention weights start uniform; the projections are Xavier-initialized with zero bias.
        """
        nn.init.zeros_(self.sampling_offsets.weight)
        angles = torch.arange(self.num_heads) * (2 * math.pi / self.num_heads)
        grid = torch.stack((angles.cos(), angles.sin()), -1)
        grid = (grid / grid.abs().amax(-1, keepdim=True))[:, None, None, :].repeat(1, self.num_levels, self.num_points, 1)
        grid *= torch.arange(1, self.num_points + 1)[None, None, :, None]
        with torch.no_grad():
            self.sampling_offsets.bias.copy_(grid.flatten())
        nn.init.zeros_(self.attention_weights.weight)
        nn.init.zeros_(self.attention_weights.bias)
        for layer in (self.value_proj, self.output_proj):
            nn.init.xavier_uniform_(layer.weight)
            nn.init.zeros_(layer.bias)

    _reset_parameters = init_weights

    def forward(self, query, key=None, value=None, query_pos=None, key_padding_mask=None,
                reference_points=None, spatial_shapes=None, level_start_index=None, **kwargs):
        """Map ``query`` (plus ``query_pos``) to the values sampled and weighted around ``reference_points``.

        ``value`` (default: ``query``) holds the levels of ``spatial_shapes`` flattened; reference points are
        normalized (x, y) or (cx, cy, w, h). ``key`` and ``level_start_index`` are unused. Inputs and output are
        sequence-first unless ``batch_first``.
        """
        value = query if value is None else value
        query = query if query_pos is None else query + query_pos
        if not self.batch_first:
            query, value = query.transpose(0, 1), value.transpose(0, 1)
        batch, queries, _ = query.shape
        value = self.value_proj(value)
        if key_padding_mask is not None:
            value = value.masked_fill(key_padding_mask[..., None], 0)
        value = value.reshape(batch, -1, self.num_heads, self.embed_dim // self.num_heads)
        offsets = self.sampling_offsets(query).reshape(batch, queries, self.num_heads, self.num_levels, self.num_points, 2)
        weights = self.attention_weights(query).reshape(batch, queries, self.num_heads, -1).softmax(-1)
        weights = weights.reshape(batch, queries, self.num_heads, self.num_levels, self.num_points)
        if reference_points.shape[-1] == 2:
            scale = spatial_shapes.flip(-1)
            locations = reference_points[:, :, None, :, None, :] + offsets / scale[None, None, None, :, None, :]
        elif reference_points.shape[-1] == 4:
            locations = reference_points[:, :, None, :, None, :2] + offsets / self.num_points * reference_points[:, :, None, :, None, 2:] * .5
        else:
            raise ValueError("Reference points require two or four coordinates")
        if len(spatial_shapes) != self.num_levels or int(spatial_shapes.prod(-1).sum()) != value.shape[1]:
            raise ValueError("Feature pyramid shapes differ from attention inputs")
        result = torch.zeros(batch * self.num_heads, self.embed_dim // self.num_heads, queries, device=value.device, dtype=torch.float32)
        start = 0
        for level, shape in enumerate(spatial_shapes.tolist()):
            height, width = shape
            feature = value[:, start:start + height * width].permute(0, 2, 3, 1).reshape(batch * self.num_heads, -1, height, width)
            grid = (2 * locations[:, :, :, level] - 1).transpose(1, 2).reshape(batch * self.num_heads, queries, self.num_points, 2)
            sampled = F.grid_sample(feature.float(), grid.float(), mode="bilinear", padding_mode="zeros", align_corners=False)
            attention = weights[:, :, :, level].transpose(1, 2).reshape(batch * self.num_heads, 1, queries, self.num_points)
            result = result + (sampled * attention.float()).sum(-1)
            start += height * width
        result = result.reshape(batch, self.embed_dim, queries).transpose(1, 2).to(value.dtype)
        result = self.output_proj(result)
        return result if self.batch_first else result.transpose(0, 1)
