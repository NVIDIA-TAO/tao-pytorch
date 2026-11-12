# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Rank helpers and differentiable variable-size feature gathering for torchrun-launched (Lightning DDP) training."""
import torch
from torch import distributed
from torch.distributed.nn import functional as distributed_functional


def rank() -> int:
    """Current process rank, or zero for ordinary single-process execution."""
    return distributed.get_rank() if distributed.is_initialized() else 0


def world_size() -> int:
    """Current process count, or one outside distributed execution."""
    return distributed.get_world_size() if distributed.is_initialized() else 1


def batch_weight(count: int, device: torch.device) -> float:
    """Weight a local mean so DDP's rank average becomes a sample-weighted mean."""
    if world_size() == 1:
        return 1.0
    total = torch.tensor(count, device=device, dtype=torch.long)
    distributed.all_reduce(total)
    return count * world_size() / total.item()


def gather(values: torch.Tensor) -> torch.Tensor:
    """Gather variable-length matrices, preserving gradients for floating-point features."""
    if world_size() == 1:
        return values
    shape = torch.tensor(values.shape, device=values.device, dtype=torch.long)
    shapes = [torch.empty_like(shape) for _ in range(world_size())]
    distributed.all_gather(shapes, shape)
    sizes = [tuple(item.tolist()) for item in shapes]
    rows, width = max(size[0] for size in sizes), max(size[1] for size in sizes)
    padded = torch.nn.functional.pad(values, (0, width - values.shape[1], 0, rows - values.shape[0]))
    if values.requires_grad:
        parts = distributed_functional.all_gather(padded)
    else:
        parts = [torch.empty_like(padded) for _ in sizes]
        distributed.all_gather(parts, padded)
    return torch.cat([part[:size[0]] for part, size in zip(parts, sizes)])
