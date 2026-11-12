# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Strict translation of TAO's full SigLIP2 adapter weights to Hugging Face names."""
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path

import torch

from khai_pytorch.ops.models.siglip2.utils.checkpoint import read_state_dict
from khai_pytorch.ops.models.siglip2.utils.lora import merge_lora


@dataclass(frozen=True)
class PasCheckpoint:
    """Checkpoint path and optional explicit LoRA merge settings; no neighboring files are read."""

    path: str | Path
    lora: Mapping[str, Mapping[str, int | float] | None] | None = None

    def read(self) -> dict[str, torch.Tensor]:
        """Read safe tensor weights and convert them into a complete native state dictionary."""
        return convert_pas_state(read_state_dict(self.path), self.lora)


def _logit_parameters(state: Mapping[str, torch.Tensor], outer: str, inner: str) -> dict[str, torch.Tensor]:
    """Select the trained logit pair and validate its finite scalar tensors."""
    names = ("logit_scale", "logit_bias")
    present = [outer + name in state for name in names]
    if any(present) and not all(present):
        raise ValueError("TAO checkpoint must contain both trained outer logit parameters or neither")
    prefix = outer if all(present) else inner
    converted = {}
    for name in names:
        value = state.get(prefix + name)
        if value is None or value.numel() != 1 or not torch.isfinite(value).all():
            raise ValueError(f"TAO PAS {name} must contain one finite trained scalar")
        converted[name] = value.reshape(1)
    return converted


def convert_pas_state(state: Mapping[str, torch.Tensor], lora: Mapping[str, Mapping[str, int | float] | None] | None = None) -> dict[str, torch.Tensor]:
    """Translate native or TAO weights, merging configured adapters and retaining the trained logits."""
    prefixes = ("model.backbone.inner.", "backbone.inner.")
    prefix = next((item for item in prefixes if any(key.startswith(item) for key in state)), None)
    if prefix is None:
        return merge_lora(state, lora)
    outer = "model." if prefix.startswith("model.") else ""
    mask_name = outer + "backbone.mask"
    if mask_name in state:
        mask = state[mask_name]
        if mask.shape != (1, 1) or mask.dtype != torch.int32 or mask.item() != 1:
            raise ValueError("TAO backbone.mask must be the known constant int32 [[1]] buffer")
    allowed = {outer + "logit_scale", outer + "logit_bias", mask_name}
    unexpected = [key for key in state if not key.startswith(prefix) and key not in allowed]
    if unexpected:
        raise ValueError(f"Unexpected TAO checkpoint tensors: {unexpected[:5]}")
    converted = {key.removeprefix(prefix): value for key, value in state.items() if key.startswith(prefix)}
    # New adapters train outer logits; older checkpoints train the inner pair.
    converted.update(_logit_parameters(state, outer, prefix))
    return merge_lora(converted, lora)
