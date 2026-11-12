# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""The DINOv3 encoder: the shared backbone (``models/backbones/dino_v3.py``) with this pack's weight reading."""
from khai_pytorch.ops.models.backbones.dino_v3 import VARIANTS, DINOv3Encoder, dinov3
from khai_pytorch.ops.models.dinov3.utils.checkpoint import read_timm_state_dict


def build_encoder(arch, checkpoint=None):
    """A DINOv3 encoder of TAO architecture ``arch`` (``VARIANTS``); with ``checkpoint`` (timm or Hugging Face
    layout), its weights loaded strictly, else uninitialized.
    """
    encoder = dinov3(arch)
    if checkpoint is not None:
        encoder.inner.load_state_dict(read_timm_state_dict(checkpoint, encoder.inner.state_dict()), strict=True)
    return encoder


__all__ = ["VARIANTS", "DINOv3Encoder", "build_encoder"]
