# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""SigLIP/CLIP objectives, metadata-positive weighting and optional teacher regularization."""
from dataclasses import dataclass
from typing import Any

import torch
from torch import nn
from torch.nn import functional

from khai_pytorch.ops.models.siglip2.model.distributed import gather
from khai_pytorch.ops.models.siglip2.model.loss import PairMetadata


@dataclass
class Features:
    """Normalized image/text features and learned logit calibration."""

    images: torch.Tensor
    texts: torch.Tensor
    scale: torch.Tensor
    bias: torch.Tensor

    def global_batch(self) -> "Features":
        """Gather features with gradients while retaining replicated scalar calibration."""
        return Features(gather(self.images), gather(self.texts), self.scale, self.bias)


class TrainingEncoder(nn.Module):
    """Expose all trainable outputs through DDP's forward graph."""

    def __init__(self, model: nn.Module) -> None:
        """Retain the independently checkpointed dual encoder."""
        super().__init__()
        self.model = model

    def forward(self, images: dict, texts: dict) -> tuple[torch.Tensor, ...]:
        """Encode both towers and return calibration inside the DDP forward graph."""
        return (self.model.encode_image(images).float(), self.model.encode_text(texts).float(),
                self.model.inner.logit_scale.float().exp(), self.model.inner.logit_bias.float())


def _metadata_on_device(metadata: PairMetadata, device: torch.device) -> PairMetadata:
    """Move normalized metadata without changing its integer semantics."""
    values = [None if value is None else value.to(device) for value in
              (metadata.image_attributes, metadata.text_attributes, metadata.image_accessories, metadata.text_accessories)]
    return PairMetadata(*values)


def global_metadata(metadata: PairMetadata | None) -> PairMetadata | None:
    """Gather attributes and zero-padded accessory IDs in the same order as features."""
    if metadata is None:
        return None
    values = [None if value is None else gather(value) for value in
              (metadata.image_attributes, metadata.text_attributes, metadata.image_accessories, metadata.text_accessories)]
    return PairMetadata(*values)


def _siglip(logits: torch.Tensor, roles: tuple[torch.Tensor, torch.Tensor], options: dict[str, Any]) -> torch.Tensor:
    """Retain diagonal positives; leave ``ignored`` pairs out and count ``promoted`` pairs as weighted positives."""
    ignored, promoted = roles
    labels = torch.eye(len(logits), dtype=logits.dtype, device=logits.device) * 2 - 1
    weights = torch.ones_like(logits)
    weights[ignored] = 0
    labels[promoted] = 1
    weights[promoted] = options["compatible_positive_weight"]
    if options["compatible_positive_normalization"] == "per_query":
        counts = promoted.sum(dim=0).clamp_min(1)
        weights = torch.where(promoted, weights / counts, weights)
    return -(functional.logsigmoid(labels * logits) * weights).sum() / len(logits)


def _pair_roles(compatible: torch.Tensor, evidence: torch.Tensor | None, mode: str) -> tuple[torch.Tensor, ...]:
    """The off-diagonal pairs the loss ignores and those it promotes to positives, as TAO's masked SigLIP loss
    does: an ``ignore`` mode leaves every compatible pair out; a ``positive`` mode promotes the compatible pairs
    of each text query with ``evidence`` (columns) and leaves out those of a query without any."""
    off_diagonal = compatible & ~torch.eye(len(compatible), dtype=torch.bool, device=compatible.device)
    promoted = torch.zeros_like(off_diagonal)
    if mode.endswith("positive"):
        promoted = off_diagonal & evidence[None, :]
    return off_diagonal & ~promoted, promoted


def _triplet(similarities: torch.Tensor, margin: float) -> torch.Tensor:
    """Symmetric paired-caption batch-hard triplet loss, matching TAO's local objective."""
    if len(similarities) < 2:
        return similarities.sum() * 0
    mask = torch.eye(len(similarities), dtype=torch.bool, device=similarities.device)
    negative = similarities.masked_fill(mask, -torch.inf)
    positive = similarities.diagonal()
    image_loss = functional.relu(margin + negative.max(dim=1).values - positive).mean()
    text_loss = functional.relu(margin + negative.max(dim=0).values - positive).mean()
    return (image_loss + text_loss) / 2


def contrastive_loss(features: Features, metadata: PairMetadata | None, options: dict[str, Any]) -> torch.Tensor:
    """Compute the configured global or local objective with explicit metadata requirements."""
    if metadata is not None:
        metadata = _metadata_on_device(metadata, features.images.device)
    if options["siglip_loss_dist_impl"] == "gather":
        features, metadata = features.global_batch(), global_metadata(metadata)
    similarities = features.images @ features.texts.T
    logits = features.scale * similarities + features.bias
    if logits.shape[0] == 0 or logits.shape[0] != logits.shape[1]:
        raise ValueError("Contrastive training requires a nonempty batch of aligned pairs")
    mode = options["siglip_loss_mask_mode"]
    compatible = torch.eye(len(logits), dtype=torch.bool, device=logits.device)
    evidence = None
    if mode != "none":
        if metadata is None:
            raise ValueError("Configured PAS loss requires attribute metadata")
        kind = "accessory_masked" if "accessory" in mode else "metadata_masked"
        compatible = metadata.compatibility(kind).T
        if compatible.shape != logits.shape or not compatible.diagonal().all():
            raise ValueError("PAS metadata must align with each paired image and caption")
        evidence = metadata.query_evidence(kind)
    if options["loss_type"] == "clip":
        labels = torch.arange(len(logits), device=logits.device)
        loss = (functional.cross_entropy(logits, labels) + functional.cross_entropy(logits.T, labels)) / 2
    else:
        loss = _siglip(logits, _pair_roles(compatible, evidence, mode), options)
    return loss + options["triplet_loss_weight"] * _triplet(similarities, options["triplet_margin"])


def teacher_loss(student: Features, teacher: Features, options: dict[str, Any]) -> torch.Tensor:
    """Preserve normalized embeddings and their cross-modal similarity geometry."""
    mse = (functional.mse_loss(student.images, teacher.images) + functional.mse_loss(student.texts, teacher.texts)) / 2
    cosine = (2 - (student.images * teacher.images).sum(-1).mean() - (student.texts * teacher.texts).sum(-1).mean()) / 2
    similarity = functional.mse_loss(student.images @ student.texts.T, teacher.images @ teacher.texts.T)
    return options["embedding_mse_weight"] * mse + options["cosine_weight"] * cosine + options["similarity_weight"] * similarity
