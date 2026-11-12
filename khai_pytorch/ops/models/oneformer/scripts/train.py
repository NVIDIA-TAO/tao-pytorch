# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""OneFormer fine-tuning (semantic task) with TAO's loss and optimizer; the core Trainer owns the loop.

    khai-op train --model oneformer --checkpoint model.pth --data annotations.jsonl --images images/ --output out/ --config config.json

Loss (TAO/OneFormer): Hungarian matching on class (2), point-sampled mask BCE (5) and dice (5); the same losses on
the 9 auxiliary decoder outputs; query-text contrastive loss (0.5) on the final output. No-object class weight 0.1.
Optimizer (TAO): AdamW over the network (the contrastive temperature stays at its checkpoint value, as in TAO);
backbone learning rate x ``backbone_multiplier``; no weight decay for norms, embeddings and Swin position tables.

Two TAO settings are applied here although TAO's own code never attaches them (its ``clip_gradients`` and
scheduler lookups read the wrong config node): full-model gradient clipping (``clip_norm``) and the WarmupPoly
schedule (linear warmup from ``warmup_factor`` over ``warmup_iters`` steps, times ``(1 - t/T) ** poly_power``).
"""
import math
from pathlib import Path

import torch

from khai_pytorch.ops.components.trainer import Trainer
from khai_pytorch.ops.models.oneformer.utils.criterion import SetCriterion
from khai_pytorch.ops.models.oneformer.utils.matcher import HungarianMatcher
from khai_pytorch.ops.scripts import operation_cli

PACK = Path(__file__).resolve().parents[1]
NORMS = (torch.nn.BatchNorm1d, torch.nn.BatchNorm2d, torch.nn.BatchNorm3d, torch.nn.SyncBatchNorm, torch.nn.GroupNorm,
         torch.nn.InstanceNorm1d, torch.nn.InstanceNorm2d, torch.nn.InstanceNorm3d, torch.nn.LayerNorm, torch.nn.LocalResponseNorm)


class OneFormerTrainer(Trainer):
    """TAO's loss, AdamW groups, gradient clipping and WarmupPoly schedule on shuffled samples (module docstring)."""

    shuffle = True
    criterion = None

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
        """Forward passes per optimizer step: ``train.accumulation`` (1 when unset)."""
        return int(self.train_config().get("accumulation", 1))

    def setup(self):
        """Build TAO's matcher and set criterion, keep the checkpoint's ``logit_scale`` frozen and set ``clip_norm``
        from ``train.clip_norm``.
        """
        loss = self.config["model"]["one_former"]
        matcher = HungarianMatcher(cost_class=loss["class_weight"], cost_mask=loss["mask_weight"],
                                   cost_dice=loss["dice_weight"], num_points=loss["train_num_points"])
        weights = {"loss_ce": loss["class_weight"], "loss_mask": loss["mask_weight"], "loss_dice": loss["dice_weight"],
                   "loss_contrastive": loss["contrastive_weight"]}
        if loss.get("deep_supervision", True):
            weights.update({f"{k}_{i}": v for i in range(loss["dec_layers"] - 1) for k, v in list(weights.items())})
        self.criterion = SetCriterion(
            self.config["model"]["sem_seg_head"]["num_classes"], matcher=matcher, weight_dict=weights,
            eos_coef=loss["no_object_weight"], losses=["labels", "masks", "contrastive"],
            num_points=loss["train_num_points"], oversample_ratio=loss["oversample_ratio"],
            importance_sample_ratio=loss["importance_sample_ratio"],
            contrast_temperature=loss["contrastive_temperature"]).to(self.pack.device)
        state = {k: v for k, v in (self.pack.criterion_state or {}).items() if k == "logit_scale"}
        self.criterion.load_state_dict(state, strict=False)  # empty_weight is rebuilt from no_object_weight.
        self.criterion.logit_scale.requires_grad_(False)
        self.clip_norm = self.train_config().get("clip_norm")

    def build_optimizer(self):
        """AdamW, one group per parameter: the backbone at ``backbone_multiplier`` x the learning rate; no weight
        decay for norms, embeddings and Swin position tables.
        """
        settings = self.train_config()
        lr, decay = float(settings["lr"]), float(settings["weight_decay"])
        groups, seen = [], set()
        for module_name, module in self.model.named_modules():
            for name, value in module.named_parameters(recurse=False):
                if not value.requires_grad or id(value) in seen:
                    continue
                seen.add(id(value))
                group = {"params": [value], "lr": lr, "weight_decay": decay}
                if "backbone" in module_name:
                    group["lr"] = lr * float(settings["backbone_multiplier"])
                if ("relative_position_bias_table" in name or "absolute_pos_embed" in name or
                        isinstance(module, (NORMS + (torch.nn.Embedding,)))):
                    group["weight_decay"] = 0.0
                groups.append(group)
        return torch.optim.AdamW(groups, lr=lr, weight_decay=decay)

    def build_scheduler(self, optimizer, total_steps):
        """WarmupPoly: a linear warmup from ``warmup_factor`` over ``warmup_iters`` steps, times
        ``(1 - t/T) ** poly_power`` (``T``: ``total_steps``).
        """
        settings = self.train_config()
        warmup, factor, power = int(settings["warmup_iters"]), float(settings["warmup_factor"]), float(settings["poly_power"])

        def rule(step):
            alpha = 1.0 if step >= warmup else factor * (1 - step / warmup) + step / warmup
            return alpha * math.pow(max(0.0, 1.0 - step / total_steps), power)
        return torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda=rule)

    def training_step(self, batch):
        """The batch's loss: the criterion's terms weighted by its ``weight_dict`` (unweighted terms left out)."""
        device = self.pack.device
        outputs = self.model(batch["image"].to(device), batch["task"].to(device), batch["texts"].to(device))
        targets = [{"labels": t["labels"].to(device), "masks": t["masks"].to(device)} for t in batch["targets"]]
        losses = self.criterion(outputs, targets)
        return sum(losses[k] * self.criterion.weight_dict[k] for k in losses if k in self.criterion.weight_dict)

    def save_checkpoint(self, path):
        """Write the state dict, the criterion's ``logit_scale``, the model id and the ``model`` configuration to
        ``path``.
        """
        torch.save({"state_dict": self.model.state_dict(), "criterion": {"logit_scale": self.criterion.logit_scale.detach().cpu()},
                    "khai_model": "oneformer", "model_config": self.config["model"]}, path)


def main(argv=None):
    """Command line for ``train`` (KHAI's shared flow); prints the result."""
    operation_cli(PACK, "train", argv)


if __name__ == "__main__":
    main()
