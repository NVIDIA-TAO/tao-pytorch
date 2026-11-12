# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
# Adapted to KHAI's shared backbone; see ../NOTICE for changes and source provenance.
"""TAO-style SigLIP2 image/text embeddings using the shared Hugging Face backbone."""
from pathlib import Path

import torch
from torch import nn
from torch.nn import functional

from khai_pytorch.ops.models.backbones.siglip2 import SigLIP2Encoder, siglip2
from khai_pytorch.ops.models.siglip2.utils.dual_checkpoint import PasCheckpoint
from khai_pytorch.ops.models.siglip2.utils.tensors import TensorInputs, to_model_inputs


class SigLIP2DualEncoder(nn.Module):
    """Normalized image/text vectors and SigLIP's calibrated pair logits."""

    def __init__(self, backbone: SigLIP2Encoder) -> None:
        """Retain the shared backbone and its architecture metadata."""
        super().__init__()
        self.backbone = backbone

    @property
    def inner(self) -> nn.Module:
        """The full Hugging Face model, including both towers and learned logit parameters."""
        return self.backbone.inner

    def to_inputs(self, inputs: TensorInputs) -> dict[str, torch.Tensor]:
        """Move processor outputs to the weights; preserve integer masks, shapes and token IDs."""
        return to_model_inputs(inputs, self)

    def encode_image(self, inputs: TensorInputs) -> torch.Tensor:
        """Encode processor outputs; NaFlex requires its true patch mask and spatial shapes."""
        if self.backbone.is_dynamic and not {"pixel_attention_mask", "spatial_shapes"} <= inputs.keys():
            raise ValueError("NaFlex images require pixel_attention_mask and spatial_shapes")
        inputs = self.to_inputs(inputs)
        features = self.backbone(inputs["pixel_values"], inputs.get("pixel_attention_mask"), inputs.get("spatial_shapes"))
        return functional.normalize(features, dim=-1)

    def encode_text(self, inputs: TensorInputs) -> torch.Tensor:
        """Encode token IDs/masks to the same normalized space as images."""
        features = self.inner.get_text_features(**self.to_inputs(inputs))
        return functional.normalize(features, dim=-1)

    def forward(self, images: TensorInputs, texts: TensorInputs) -> torch.Tensor:
        """Image-by-text logits, computed in float32 for a stable sigmoid loss."""
        similarities = self.encode_image(images).float() @ self.encode_text(texts).float().T
        return self.inner.logit_scale.float().exp() * similarities + self.inner.logit_bias.float()


def build_dual_encoder(version: str, snapshot: str | Path, checkpoint: str | Path | PasCheckpoint) -> SigLIP2DualEncoder:
    """Build from staged architecture and strictly load native or TAO full-model weights."""
    snapshot = Path(snapshot)
    if not (snapshot / "config.json").is_file():
        raise ValueError("SigLIP2/PAS requires a staged snapshot containing config.json")
    backbone = siglip2(version, str(snapshot))
    source = checkpoint if isinstance(checkpoint, PasCheckpoint) else PasCheckpoint(checkpoint)
    backbone.inner.load_state_dict(source.read(), strict=True)
    return SigLIP2DualEncoder(backbone)
