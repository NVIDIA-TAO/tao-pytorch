# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""OneFormer checkpoints: original SHI-Labs/detectron2 (``{"model": ...}``), TAO Lightning (``{"state_dict": {"model.*",
"criterion.*"}}``) and KHAI (``{"state_dict", "criterion"}``) files share TAO's module names; this reads all three.

Hugging Face ``transformers`` exports use other names and are refused: the same repositories ship the original
``.pth`` (see ``scripts/setup.py``). Unused Swin classification-head tensors (``backbone.head.*``) are dropped.
"""
import torch

from khai_pytorch.ops import checkpoints
WRAPPERS = ("module.", "_orig_mod.")
TOP_LEVEL = ("backbone.", "sem_seg_head.", "task_mlp.", "text_encoder.", "text_projector.", "prompt_ctx.")


def strip(key):
    """``key`` without wrapper prefixes (``module.``, ``_orig_mod.``) or the TAO Lightning ``model.`` prefix."""
    changed = True
    while changed:
        changed = False
        for prefix in WRAPPERS:
            if key.startswith(prefix):
                key, changed = key[len(prefix):], True
    if key.startswith("model.") and key[len("model."):].startswith(TOP_LEVEL):
        key = key[len("model."):]  # TAO's Lightning module holds the network as ``model``.
    return key


def read_state_dict(path):
    """(network state, criterion state) from a torch or safetensors OneFormer checkpoint."""
    value = checkpoints.load(path)
    criterion = {}
    if isinstance(value, dict) and isinstance(value.get("criterion"), dict):
        criterion = dict(value["criterion"])
    if isinstance(value, dict):
        value = value.get("state_dict", value.get("model", value))
    if not isinstance(value, dict) or not value or not all(isinstance(v, torch.Tensor) for v in value.values()):
        raise ValueError("A OneFormer checkpoint must hold a non-empty tensor state dict")
    if any(k.startswith(("model.pixel_level_module.", "model.transformer_module.", "pixel_level_module.")) for k in value):
        raise ValueError("Hugging Face transformers OneFormer weights are not converted; use the original .pth checkpoint "
                         "shipped in the same repository (scripts/setup.py does this)")
    state = {}
    for key, tensor in value.items():
        key = strip(key)
        if key.startswith("criterion."):
            criterion[key[len("criterion."):]] = tensor
        elif not key.startswith("backbone.head."):
            state[key] = tensor
    return state, criterion


def load(model, path, mode="strict"):
    """Load ``path`` into ``model``; ``strict``: exact keys and shapes; ``compatible``: the shape-matching subset
    (e.g. a different class count), reporting what kept its initialization.
    """
    state, criterion = read_state_dict(path)
    if mode == "strict":
        model.load_state_dict(state, strict=True)
        return {"loaded": len(state), "kept_initialized": 0}, criterion
    target = model.state_dict()
    loaded = {k: v for k, v in state.items() if k in target and target[k].shape == v.shape}
    if not loaded:
        raise ValueError("No checkpoint tensor matches this OneFormer configuration")
    model.load_state_dict(loaded, strict=False)
    return {"loaded": len(loaded), "kept_initialized": len(set(target) - set(loaded))}, criterion
