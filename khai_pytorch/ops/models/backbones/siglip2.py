# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
# Ported for KHAI from NVIDIA TAO PyTorch (nvidia_tao_pytorch/cv/backbone_v2/siglip2.py), Apache-2.0.
# Changes: BackboneBase/registry removed; the architecture comes from a local Hugging Face snapshot
# (packs load the weights); no trust_remote_code; base-size releases added.
"""SigLIP2 vision tower: the pooled image embedding (``pooler_output``), as TAO's SigLIP2Wrapper returns."""
import torch.nn as nn
from transformers import AutoConfig, AutoModel

from khai_pytorch.ops.models.siglip2.utils.snapshot import release


class SigLIP2Encoder(nn.Module):
    """A Hugging Face SigLIP2 model (``inner``, both towers) as an image encoder; ``forward`` runs its vision tower.

    ``is_dynamic`` marks NaFlex releases; ``num_features`` is the vision embedding width.
    """

    def __init__(self, hf_model, is_dynamic):
        """Retain the shared backbone and its architecture metadata."""
        super().__init__()
        self.inner, self.is_dynamic = hf_model, is_dynamic
        self.num_features = hf_model.vision_model.config.hidden_size

    def forward(self, pixel_values, attention_mask=None, spatial_shapes=None):
        """Processor outputs -> pooled image embeddings (B, ``num_features``); NaFlex also uses the mask and shapes."""
        extra = {"pixel_attention_mask": attention_mask, "spatial_shapes": spatial_shapes} if self.is_dynamic else {}
        return self.inner.get_image_features(pixel_values=pixel_values, **extra)


def siglip2(version, snapshot):
    """An uninitialized ``SigLIP2Encoder`` built from the config of the local Hugging Face ``snapshot``.

    The whole model is built (text tower too), so full SigLIP2 checkpoints load strictly into ``inner``; ``version``'s
    core release record says whether it is a NaFlex release.
    """
    is_dynamic = release(version).is_dynamic
    config = AutoConfig.from_pretrained(snapshot, local_files_only=True)
    expected_type = "siglip2" if is_dynamic else "siglip"
    if config.model_type != expected_type:
        raise ValueError(f"{version} requires a {expected_type} architecture")
    return SigLIP2Encoder(AutoModel.from_config(config), is_dynamic)
