# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""embedding.retrieval.v1: the shared fine-tuning objective every encoder of this task trains with.

Supervised contrastive learning (SupCon, Khosla et al. 2020) on two augmented views of each training image:

- **positives** of a view: the other view of its image, and every view of another image with the same ``identity`` in
  the batch;
- **negatives**: every other view in the batch;
- **loss** per view: minus the mean, over its positives, of the log-softmax of cosine similarity / ``temperature``
  against every other view.

A singleton identity (DEFT's mining selects images, not identities) still has its two views, so every view has a
positive; identities with several images add label positives. The sample order keeps up to ``images_per_identity``
images of one identity together (``identity_order``), so batches hold such pairs.

Only the encoder's last ``trainable_blocks`` blocks and its final norm / pooling head train; the rest stays as
released, which bounds the drift from the pretrained embedding (DEFT also keeps a round only when the proxy improves).
AdamW (no weight decay on biases and norms), linear warmup over ``warmup_fraction`` of the steps, then cosine decay.
Values: the pack's ``train`` configuration (``defaults.train`` of its khai catalog manifest). Training runs in the
weights' dtype (``float32``: the default).

A pack subclasses ``RetrievalTrainer`` with ``trainable_modules(count)``, ``embed(views)`` and ``save_checkpoint``,
and its DataModule returns ``two_views`` samples and collates them with ``collate_views``.
"""
from collections import defaultdict
from collections.abc import Callable, Sequence
import math
import random
from typing import Any

import torch
from torchvision import transforms

from khai.op.components.base import UnsupportedOperation
from khai_pytorch.ops.components.trainer import Trainer, TrainingJob
from khai.op.tasks.common import Record

NO_DECAY_DIMENSIONS = 1          # biases and norm scales (1-D parameters) take no weight decay


def supcon_loss(embeddings: Any, labels: Any, temperature: float) -> Any:
    """The supervised contrastive loss of ``embeddings`` (N x D) whose rows with equal ``labels`` are positives."""
    unit = torch.nn.functional.normalize(embeddings.float(), dim=1)
    itself = torch.eye(len(unit), dtype=torch.bool, device=unit.device)
    logits = (unit @ unit.T / temperature).masked_fill(itself, float("-inf"))
    positives = (labels[:, None] == labels[None, :]) & ~itself
    counts = positives.sum(dim=1)
    if bool((counts == 0).any()):
        raise ValueError("Every view needs a positive: give each image two views")
    log_probability = logits - torch.logsumexp(logits, dim=1, keepdim=True)
    return (-(log_probability.masked_fill(~positives, 0).sum(dim=1) / counts)).mean()


def identity_order(identities: Sequence[str], group: int, seed: int) -> list[int]:
    """Sample indices with up to ``group`` images of one identity together; the groups, and the images in each, in an
    order seeded by ``seed``.
    """
    rng = random.Random(seed)
    members = defaultdict(list)
    for index, identity in enumerate(identities):
        members[identity].append(index)
    groups = []
    for indices in members.values():
        rng.shuffle(indices)
        groups += [indices[start:start + group] for start in range(0, len(indices), group)]
    rng.shuffle(groups)
    return [index for chunk in groups for index in chunk]


def last_blocks(blocks: Sequence[Any], count: int) -> list[Any]:
    """The last ``count`` of an encoder's ``blocks``; ``count`` beyond the encoder's depth is refused."""
    if not 0 <= count <= len(blocks):
        raise ValueError(f"trainable_blocks must be between 0 and the encoder's {len(blocks)} blocks")
    return list(blocks)[len(blocks) - count:]


def two_views(image: Any, augmentation: Record) -> list[Any]:
    """Two random views of a PIL ``image``: a resized crop of at least ``min_scale`` of its area, flipped
    horizontally with ``hflip_probability`` (torch's random state; ``RetrievalTrainer.setup`` seeds it).
    """
    view = transforms.Compose([
        transforms.RandomResizedCrop((image.height, image.width), scale=(augmentation["min_scale"], 1.0)),
        transforms.RandomHorizontalFlip(augmentation["hflip_probability"])])
    return [view(image), view(image)]


def collate_views(samples: Sequence[Record], join: Callable[[list[Any]], Any]) -> dict[str, Any]:
    """One contrastive batch: every sample's first view, then every second view (``join`` combines a pack's model
    inputs), and each view's identity label.
    """
    names = {identity: label for label, identity in enumerate(dict.fromkeys(s["identity"] for s in samples))}
    labels = [names[sample["identity"]] for sample in samples]
    return {"views": join([s["views"][0] for s in samples] + [s["views"][1] for s in samples]),
            "labels": torch.tensor(labels + labels)}


class RetrievalTrainer(Trainer):
    """The shared retrieval fine-tuning (see the module docstring). Subclasses implement ``trainable_modules``,
    ``embed`` and ``save_checkpoint``.
    """

    identities: Sequence[str] = ()

    def trainable_modules(self, count: int) -> list[Any]:
        """The encoder's last ``count`` blocks and its final norm / pooling head."""
        raise UnsupportedOperation(f"{self.model_id} does not implement RetrievalTrainer.trainable_modules")

    def embed(self, views: Any) -> Any:
        """The embeddings (N x D) of a batch of views (``collate_views``'s ``views``)."""
        raise UnsupportedOperation(f"{self.model_id} does not implement RetrievalTrainer.embed")

    def train_config(self) -> Record:
        """The pack configuration's ``train`` values."""
        return self.config["train"]

    def default_epochs(self) -> int:
        """Epochs when the job requests none: ``train.epochs``."""
        return int(self.train_config()["epochs"])

    def batch_size(self) -> int:
        """Images per forward pass (``train.batch_size``); each gives two views."""
        return int(self.train_config()["batch_size"])

    def accumulation_steps(self) -> int:
        """Forward passes per optimizer step (``train.accumulation``)."""
        return int(self.train_config()["accumulation"])

    def fit(self, job: TrainingJob) -> Any:
        """Record the rows' identities for the sample order, then train with the base loop."""
        self.identities = [str(row["identity"]) for row in job.rows]
        return super().fit(job)

    def order(self, count: int, epoch: int) -> list[int]:
        """The epoch's order: up to ``train.images_per_identity`` images of one identity together, seeded per epoch."""
        return identity_order(self.identities, int(self.train_config()["images_per_identity"]),
                              self.config.get("seed", 0) + epoch)

    def setup(self) -> None:
        """Seed the views' augmentation; freeze the encoder but its last ``trainable_blocks`` blocks and head."""
        torch.manual_seed(self.config.get("seed", 0))
        for parameter in self.model.parameters():
            parameter.requires_grad_(False)
        for module in self.trainable_modules(int(self.train_config()["trainable_blocks"])):
            for parameter in module.parameters():
                parameter.requires_grad_(True)

    def parameters(self) -> list[Any]:
        """The parameters ``setup`` left trainable."""
        return [parameter for parameter in self.model.parameters() if parameter.requires_grad]

    def build_optimizer(self) -> Any:
        """AdamW over the trainable parameters, without weight decay on biases and norm scales."""
        settings, trained = self.train_config(), self.parameters()
        decay = [p for p in trained if p.ndim > NO_DECAY_DIMENSIONS]
        rest = [p for p in trained if p.ndim <= NO_DECAY_DIMENSIONS]
        groups = [{"params": decay, "weight_decay": float(settings["weight_decay"])}, {"params": rest, "weight_decay": 0.0}]
        return torch.optim.AdamW([group for group in groups if group["params"]], lr=float(settings["lr"]))

    def build_scheduler(self, optimizer: Any, total_steps: int) -> Any:
        """Linear warmup over ``warmup_fraction`` of the steps, then cosine decay to zero."""
        warmup = int(total_steps * float(self.train_config()["warmup_fraction"]))

        def factor(step: int) -> float:
            """The learning-rate multiplier after ``step`` optimizer steps."""
            if step < warmup:
                return (step + 1) / warmup
            return 0.5 * (1 + math.cos(math.pi * (step - warmup) / max(1, total_steps - warmup)))
        return torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda=factor)

    def training_step(self, batch: Record) -> Any:
        """The SupCon loss of one batch of views (``train.temperature``)."""
        embeddings = self.embed(batch["views"])
        return supcon_loss(embeddings, batch["labels"].to(embeddings.device), float(self.train_config()["temperature"]))


__all__ = ["RetrievalTrainer", "collate_views", "identity_order", "last_blocks", "supcon_loss", "two_views"]
