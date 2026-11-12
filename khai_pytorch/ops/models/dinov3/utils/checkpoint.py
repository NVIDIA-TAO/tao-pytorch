# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
# validate_timm_layout ported for KHAI from NVIDIA TAO PyTorch (cv/backbone_v2/dino_v3.py
# validate_dinov3_checkpoint), Apache-2.0.
"""Read DINOv3 weights in timm layout; Hugging Face exports are converted with TAO's remapping (HF -> TAO -> timm).

Raw TAO SSL checkpoints are refused, as TAO refuses them: export the backbone first with
``checkpoint_remap.convert_ssl_to_timm`` (it picks the teacher/student branch and folds LoRA).
"""
import torch

from khai_pytorch.ops import checkpoints
from khai_pytorch.ops.models.dinov3.utils import checkpoint_remap as remap

WRAPPERS = ("inner.", "vit.")
SSL_MARKERS = ("mask_token", "register_tokens")


def strip(key):
    """``key`` without a wrapper prefix (``inner.`` or ``vit.``)."""
    prefix = next((p for p in WRAPPERS if key.startswith(p)), "")
    return key[len(prefix):]


def read_raw(path):
    """The tensor state dict of a checkpoint file, taken from ``state_dict`` or ``model`` when nested; ValueError
    unless it is a non-empty dict of tensors.
    """
    value = checkpoints.load(path)
    state = value.get("state_dict", value.get("model", value)) if isinstance(value, dict) else None
    if not isinstance(state, dict) or not state or not all(isinstance(v, torch.Tensor) for v in state.values()):
        raise ValueError("A DINOv3 checkpoint must hold a non-empty tensor state dict")
    return state


def validate_timm_layout(state_dict):
    """TAO's check that ``state_dict`` is a downstream timm-layout backbone. ValueError for a raw SSL checkpoint
    (``mask_token``, ``register_tokens``, LayerScale ``ls1``/``ls2`` gammas, ``teacher.``/``student.`` keys) or one
    without ``cls_token``, ``patch_embed.proj.weight`` and block 0.
    """
    keys = {strip(k) for k in state_dict}
    if keys & set(SSL_MARKERS) or any(k.endswith((".ls1.gamma", ".ls2.gamma")) or k.startswith(("teacher.", "student."))
                                      for k in keys):
        raise ValueError("Raw TAO DINOv3 SSL checkpoints are not accepted; export the backbone with "
                         "checkpoint_remap.convert_ssl_to_timm first")
    if not {"cls_token", "patch_embed.proj.weight"} <= keys or not any(k.startswith("blocks.0.") for k in keys):
        raise ValueError("DINOv3 checkpoint is not a compatible timm-format backbone")


def read_timm_state_dict(path, reference):
    """A timm-layout state dict, wrapper prefixes stripped, from a timm or Hugging Face transformers DINOv3
    checkpoint; ValueError when ``validate_timm_layout`` refuses it.

    ``reference`` is the target timm model's state dict; it decides whether SwiGLU projections are split (H+/7B).
    """
    state = read_raw(path)
    if remap.is_hf_dinov3_state_dict(state):
        state = remap.split_fused_swiglu_fc1(remap.remap_tao_backbone_to_timm(remap.convert_hf_to_tao(state)), reference)
    validate_timm_layout(state)
    return {strip(k): v for k, v in state.items()}
