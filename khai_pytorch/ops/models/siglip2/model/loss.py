# Copyright (c) 2026, NVIDIA CORPORATION. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
# Adapted to KHAI's shared Trainer; changes and source provenance are recorded in ../NOTICE.
"""Local SigLIP loss and TAO PAS metadata masks; compatible off-diagonal pairs are ignored."""
from dataclasses import dataclass

import torch
from torch.nn import functional


def attribute_matches(images: torch.Tensor, texts: torch.Tensor) -> torch.Tensor:
    """Text-by-image compatibility; negative query values are wildcards (images are never wildcards)."""
    if images.ndim != 2 or texts.ndim != 2 or images.shape[1] != texts.shape[1]:
        raise ValueError("Attribute tensors must be matrices with the same attribute width")
    return ((texts[:, None, :] < 0) | (texts[:, None, :] == images[None, :, :])).all(dim=-1)


def accessory_matches(images: torch.Tensor, texts: torch.Tensor) -> torch.Tensor:
    """Text-by-image compatibility: all positive query IDs must occur in the image; zero pads."""
    if images.ndim != 2 or texts.ndim != 2 or (images < 0).any() or (texts < 0).any():
        raise ValueError("Accessory tensors must be nonnegative matrices with zero padding")
    present = (texts[:, None, :, None] == images[None, :, None, :]).any(dim=-1)
    return (present | (texts[:, None, :] == 0)).all(dim=-1)


@dataclass(frozen=True)
class PairMetadata:
    """Normalized integer metadata for a batch of aligned image/caption pairs."""

    image_attributes: torch.Tensor
    text_attributes: torch.Tensor
    image_accessories: torch.Tensor | None = None
    text_accessories: torch.Tensor | None = None

    def compatibility(self, kind: str) -> torch.Tensor:
        """Compute text-by-image matches; accessory mode also requires subset compatibility."""
        matches = attribute_matches(self.image_attributes, self.text_attributes)
        if kind == "accessory_masked":
            if self.image_accessories is None or self.text_accessories is None:
                raise ValueError("Accessory masking requires both image and text accessory IDs")
            accessories = accessory_matches(self.image_accessories, self.text_accessories)
            if accessories.shape != matches.shape:
                raise ValueError("Attribute and accessory batch sizes must match")
            matches = matches & accessories
        return matches

    def query_evidence(self, kind: str) -> torch.Tensor:
        """Which text queries state something an image can match: a known attribute or, for accessory
        masking, a required accessory (TAO's ``query_has_evidence``)."""
        evidence = (self.text_attributes >= 0).any(dim=-1)
        if kind == "accessory_masked":
            evidence = evidence | (self.text_accessories > 0).any(dim=-1)
        return evidence


def paired_siglip_loss(logits: torch.Tensor, metadata: PairMetadata | None, kind: str) -> torch.Tensor:
    """Sum valid sigmoid terms divided by image count, preserving TAO's loss scale."""
    if kind not in {"siglip", "metadata_masked", "accessory_masked"}:
        raise ValueError(f"Unsupported paired-caption loss: {kind}")
    if logits.ndim != 2 or logits.shape[0] == 0 or logits.shape[0] != logits.shape[1]:
        raise ValueError("Paired SigLIP training requires a nonempty square logit matrix")
    diagonal = torch.eye(len(logits), dtype=torch.bool, device=logits.device)
    valid = torch.ones_like(diagonal)
    if kind != "siglip":
        if metadata is None:
            raise ValueError("Metadata masking requires aligned image/text metadata")
        compatible = metadata.compatibility(kind).to(logits.device).T
        if compatible.shape != logits.shape or not compatible.diagonal().all():
            raise ValueError("Metadata must match the batch and each caption's paired image")
        valid = ~compatible | diagonal
    labels = diagonal.to(logits.dtype) * 2 - 1
    return -functional.logsigmoid(labels * logits).masked_select(valid).sum() / len(logits)
