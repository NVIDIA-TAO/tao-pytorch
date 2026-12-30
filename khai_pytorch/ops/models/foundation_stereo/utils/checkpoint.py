# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Readers for the checkpoints the stereo networks and their backbones start from."""
from collections.abc import Mapping
import os
from typing import Any

import torch
from torch import nn

LIGHTNING_VERSION_KEY = "pytorch-lightning_version"
LIGHTNING_MODEL_PREFIX = "model."
DDP_PREFIX = "module."
WRAPPER_KEYS = ("model", "state_dict", "model_state_dict")


def load_weights(path: str | os.PathLike, map_location: str = "cpu") -> Any:
    """The contents of a ``.safetensors`` file or a ``torch.save`` checkpoint at ``path``."""
    if str(path).endswith(".safetensors"):
        from safetensors.torch import load_file
        return load_file(str(path), device=map_location)
    return torch.load(path, map_location=map_location, weights_only=False)


def extract_state_dict(loaded: Any) -> dict[str, torch.Tensor]:
    """A plain state dict from a ``torch.load`` result: a pickled module, a wrapper dict (Lightning's
    ``state_dict``, a training run's ``model``) or a state dict itself; ValueError for anything else.
    """
    if isinstance(loaded, nn.Module):
        return loaded.state_dict()
    if isinstance(loaded, Mapping):
        for key in WRAPPER_KEYS:
            if isinstance(loaded.get(key), Mapping):
                return dict(loaded[key])
        return dict(loaded)
    raise ValueError(f"Unsupported checkpoint payload: {type(loaded).__name__}")


def strip_prefixes(state: Mapping[str, torch.Tensor]) -> dict[str, torch.Tensor]:
    """``state`` without a Lightning module's leading ``model.`` and then a DDP wrapper's ``module.``."""
    for prefix in (LIGHTNING_MODEL_PREFIX, DDP_PREFIX):
        if any(key.startswith(prefix) for key in state):
            state = {key.removeprefix(prefix): value for key, value in state.items()}
    return dict(state)


def read_state_dict(path: str | os.PathLike) -> dict[str, torch.Tensor]:
    """The network weights of the checkpoint at ``path``, in the layout of the network's own ``state_dict``."""
    return strip_prefixes(extract_state_dict(load_weights(path)))


def lightning_state_dict(checkpoint: Mapping[str, Any]) -> dict[str, Any]:
    """The network weights of a PyTorch Lightning checkpoint, without the module's ``model.`` prefix."""
    return {key.removeprefix(LIGHTNING_MODEL_PREFIX): value for key, value in checkpoint["state_dict"].items()}


def parse_lighting_checkpoint_to_backbone(model_dict: Mapping[str, Any]) -> dict[str, Any]:
    """The ViT backbone weights of a Lightning checkpoint's ``state_dict`` (keys without ``model.pretrained.``)."""
    return {key.replace("model.pretrained.", ""): value for key, value in model_dict.items() if "pretrained." in key}


def parse_public_checkpoint_to_backbone(model_dict: Mapping[str, Any]) -> dict[str, Any]:
    """The ViT backbone weights of a public Depth Anything checkpoint (keys without ``pretrained.``)."""
    return {key.replace("pretrained.", ""): value for key, value in model_dict.items() if "pretrained." in key}


def load(model: nn.Module, path: str | os.PathLike, mode: str = "strict") -> dict[str, int]:
    """Load the checkpoint at ``path`` into ``model``. ``strict``: exactly the network's keys and shapes;
    ``compatible``: the shape-matching subset, the rest stays initialized. Returns ``{loaded, kept_initialized}``.
    """
    state = read_state_dict(path)
    target = model.state_dict()
    if mode == "strict":
        model.load_state_dict(state, strict=True)
        return {"loaded": len(state), "kept_initialized": 0}
    loaded = {key: value for key, value in state.items() if key in target and target[key].shape == value.shape}
    if not loaded:
        raise ValueError("No checkpoint tensor matches this stereo network configuration")
    model.load_state_dict(loaded, strict=False)
    return {"loaded": len(loaded), "kept_initialized": len(set(target) - set(loaded))}
