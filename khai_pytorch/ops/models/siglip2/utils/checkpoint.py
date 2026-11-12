# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Read safe tensor checkpoints and enforce the supported SigLIP2 checkpoint format."""
from pathlib import Path

import torch

from khai_pytorch.ops import checkpoints
CHECKPOINT_VERSION = 1


def read_state_dict(path: str | Path) -> dict[str, torch.Tensor]:
    """The tensor state dict of a checkpoint file, taken from ``state_dict`` or ``model`` when nested; ValueError
    unless it is a non-empty dict of tensors with a supported checkpoint version when specified.
    """
    value = checkpoints.load(path)
    if isinstance(value, dict) and "khai_siglip2_checkpoint_version" in value:
        version = value["khai_siglip2_checkpoint_version"]
        if type(version) is not int or version != CHECKPOINT_VERSION:
            raise ValueError(f"Unsupported SigLIP2 checkpoint version: {version!r}")
    state = value.get("state_dict", value.get("model", value)) if isinstance(value, dict) else None
    if not isinstance(state, dict) or not state or not all(isinstance(v, torch.Tensor) for v in state.values()):
        raise ValueError("An encoder checkpoint must hold a non-empty tensor state dict")
    return state
