# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""SegFormer training with TAO's optimizer recipe; the core Trainer owns the loop.

    khai-op train --model segformer --checkpoint init.pth --data annotations.jsonl --images images/ --output out/ --config config.json

TAO recipe (defaults: ``khai_pytorch/config/models/segformer/experiment.yaml`` ``train``): four parameter groups (the
decoder at ``decoder_lr_multiplier`` x the learning rate; no weight decay for biases/norms/BN), AdamW (``betas``;
Adam or SGD by ``optimizer``), per-step linear policy (``warmup_fraction`` warmup from ``warmup_start_ratio``, then
linear decay) or step policy (x``step_gamma`` every 1/``step_divisions`` of the epochs), and cross entropy on logits
upsampled to the label size with the channel ignore index.
"""
from pathlib import Path

import torch
import torch.nn.functional as F

from khai_pytorch.ops.components.trainer import Trainer
from khai_pytorch.ops.scripts import operation_cli

from khai_pytorch.ops.models.segformer.dataloader.dataset import CHANNEL_IGNORE

PACK = Path(__file__).resolve().parents[1]
NO_DECAY = ("bias", "norm", "gamma", "bn", "temperature", "token", "level_embed", "spm", "ls", "linear_fuse.1")


def cross_entropy(logits, target, ignore_index=CHANNEL_IGNORE):
    """TAO's loss: per-pixel CE of the logits upsampled to the label size (ignored pixels contribute 0), averaged
    over all pixels.
    """
    target = target.long().squeeze(1)
    if logits.shape[-1] != target.shape[-1]:
        logits = F.interpolate(logits, size=target.shape[1:], mode="bilinear", align_corners=False)
    return F.cross_entropy(logits, target, ignore_index=ignore_index, reduction="none").mean()


class SegFormerTrainer(Trainer):
    """TAO's SegFormer recipe: parameter groups, optimizer, LR policy and cross entropy (see the module docstring)."""

    def train_config(self):
        """The pack configuration's ``train`` section."""
        return self.config["train"]

    def default_epochs(self):
        """Epochs when the job requests none: ``train.epochs``."""
        return int(self.train_config()["epochs"])

    def batch_size(self):
        """Samples per forward pass: ``train.batch_size``."""
        return int(self.train_config()["batch_size"])

    def accumulation_steps(self):
        """Forward passes per optimizer step: ``train.accumulation``."""
        return int(self.train_config()["accumulation"])

    def on_epoch_start(self, epoch):
        """Training mode, with a frozen backbone (``model.freeze_backbone``) kept in eval mode as in TAO."""
        self.model.train()
        if self.config["model"].get("freeze_backbone"):
            self.model.backbone.eval()  # TAO keeps a frozen backbone in eval mode.

    def build_optimizer(self):
        """Backbone and decoder (at ``decoder_lr_multiplier`` x ``lr``) groups with and without weight decay
        (``NO_DECAY`` names); AdamW, Adam or SGD by ``train.optimizer``.
        """
        settings = self.train_config()
        lr, decay = float(settings["lr"]), float(settings["weight_decay"])
        groups = []
        for part, scale in ((self.model.backbone, 1.0), (self.model.decoder, float(settings["decoder_lr_multiplier"]))):
            params = [(n, p) for n, p in part.named_parameters() if p.requires_grad]
            groups.append({"params": [p for n, p in params if not any(s in n for s in NO_DECAY)], "lr": lr * scale, "weight_decay": decay})
            groups.append({"params": [p for n, p in params if any(s in n for s in NO_DECAY)], "lr": lr * scale, "weight_decay": 0.0})
        groups = [g for g in groups if g["params"]]
        if settings["optimizer"] == "adamw":
            return torch.optim.AdamW(groups, lr=lr, betas=tuple(settings["betas"]), weight_decay=decay)
        if settings["optimizer"] == "adam":
            return torch.optim.Adam(groups, lr=lr, weight_decay=decay)
        return torch.optim.SGD(groups, lr=lr, momentum=float(settings["momentum"]), weight_decay=decay)

    def build_scheduler(self, optimizer, total_steps):
        """The ``linear`` policy (per-step warmup, then linear decay) or the step policy (x``step_gamma`` every
        1/``step_divisions`` of the epochs).
        """
        settings = self.train_config()
        if settings["policy"] == "linear":
            warmup, start = int(total_steps * settings["warmup_fraction"]), float(settings["warmup_start_ratio"])

            def rule(step):
                if step < warmup:
                    return 1 - (1 - start) * (warmup - step) / warmup
                return 1 - (step - warmup) / float(total_steps - warmup + 1)
            return torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda=rule)
        steps_per_epoch = max(1, total_steps // self.default_epochs())
        step_epochs = max(1, self.default_epochs() // int(settings["step_divisions"]))
        return torch.optim.lr_scheduler.StepLR(optimizer, step_size=step_epochs * steps_per_epoch, gamma=float(settings["step_gamma"]))

    def training_step(self, batch):
        """Cross entropy of the batch's logits against its channel labels."""
        logits = self.model(batch["image"].to(self.pack.device))
        return cross_entropy(logits, batch["label"].to(self.pack.device))  # Labels are channels; see CHANNEL_IGNORE.

    def save_checkpoint(self, path):
        """Write the state dict, the model id, the ``model`` configuration and the class count to ``path``."""
        torch.save({"state_dict": self.model.state_dict(), "khai_model": "segformer", "model_config": self.config["model"],
                    "num_classes": self.config["num_classes"]}, path)


def main(argv=None):
    """Command line for ``train`` (KHAI's shared flow); prints the result."""
    operation_cli(PACK, "train", argv)


if __name__ == "__main__":
    main()
