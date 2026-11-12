# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
# Ported for KHAI from NVIDIA TAO PyTorch (nvidia_tao_pytorch/cv/backbone_v2/dino_v3.py), Apache-2.0.
# Changes: BackboneBase/registry removed; the timm network only (packs load the weights).
"""DINOv3 ViT (timm): the global image embedding is the CLS token after the final norm, as TAO's wrapper returns."""
import timm
import torch.nn as nn

# TAO backbone arch -> timm architecture.
VARIANTS = {"vit_s": "vit_small_patch16_dinov3", "vit_s_plus": "vit_small_plus_patch16_dinov3",
            "vit_b": "vit_base_patch16_dinov3", "vit_l": "vit_large_patch16_dinov3",
            "vit_h_plus": "vit_huge_plus_patch16_dinov3", "vit_7b": "vit_7b_patch16_dinov3"}


class DINOv3Encoder(nn.Module):
    """A timm DINOv3 ViT as an image encoder; ``num_features`` is the embedding width."""

    def __init__(self, timm_model):
        super().__init__()
        self.inner = timm_model
        self.num_features = timm_model.num_features

    def forward(self, x):
        """Images (B, 3, H, W) -> CLS-token embeddings (B, ``num_features``) after the final norm."""
        return self.inner.forward_features(x)[:, 0]  # CLS token; TAO skips timm's pooling head on purpose.


def dinov3(arch):
    """An uninitialized DINOv3 encoder of TAO architecture ``arch`` (see ``VARIANTS``)."""
    return DINOv3Encoder(timm.create_model(VARIANTS[arch], pretrained=False, num_classes=0))
