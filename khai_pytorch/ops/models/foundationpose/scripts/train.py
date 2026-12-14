# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""FoundationPose RGB-D fine-tuning inside the shared KHAI Lightning training loop."""
import math
from pathlib import Path

import numpy as np
import torch
from khai.op.components.data import read_rows
from torch import nn

from khai_pytorch.ops.components.trainer import Trainer
from khai_pytorch.ops.models.foundationpose.dataloader import render_pairs
from khai_pytorch.ops.models.foundationpose.model import (
    apply_refinement,
    corresponding_add,
    refiner_loss,
    scorer_loss,
)
from khai_pytorch.ops.models.foundationpose.scripts.weights import save_pair
from khai_pytorch.ops.scripts import operation_cli


def _proposals(item, stage, seed, epoch):
    """Reproducible camera translations and object-frame rotations about the centered mesh."""
    rng = np.random.default_rng([seed, epoch, item["scene_id"], item["im_id"], item["gt_id"]])
    count = 1 if stage == "refiner" else 5
    gt = item["pose"].cpu().numpy()
    poses = np.repeat(gt[None], count, axis=0)
    for index, pose in enumerate(poses):
        axis = rng.normal(size=3)
        axis /= np.linalg.norm(axis)
        x, y, z = axis
        cross = np.array([[0., -z, y], [z, 0., -x], [-y, x, 0.]])
        if stage == "scorer":
            # One close proposal and a range of harder negatives for independent ranking.
            angle_limit = 10 if index == 0 else 180
            shift = rng.normal(size=3)
            bound = 0.01 if index == 0 else (0.20 if index == 4 else 0.02)
            shift *= rng.uniform(0., bound) / np.linalg.norm(shift)
        else:
            angle_limit = 20
            shift = rng.uniform(-1., 1., size=3) * [0.02, 0.02, 0.05]
        angle = rng.uniform(0., math.radians(angle_limit))
        rotation = np.eye(3) + math.sin(angle) * cross + (1 - math.cos(angle)) * (cross @ cross)
        pose[:3, :3] = gt[:3, :3] @ rotation
        if pose[2, 3] + shift[2] > 0.001:
            pose[:3, 3] += shift
    return torch.from_numpy(poses)


class FoundationPoseTrainer(Trainer):
    """Train one or both released heads. In joint mode the scorer sees freshly refined poses."""
    shuffle = True

    def default_epochs(self):
        """Return the configured number of training epochs."""
        return self.config["train"]["epochs"]

    def batch_size(self):
        """Return the configured number of training instances per batch."""
        return self.config["train"]["batch_size"]

    def finite_gradients_required(self):
        """Require the trainer to check for finite gradients."""
        return True

    def setup(self):
        """Select the current training recipe and enable gradients for the active heads."""
        self.stage = self.config["train"]["stage"]
        self.recipe_version = 2
        for name, module in self.model.items():
            module.requires_grad_(self.stage in {name, "joint"})
        self.validation = None

    def train_dataloader(self, job, epoch):
        """Load the optional validation dataset and build the epoch's training loader."""
        if job.validation:
            val = job.validation
            self.validation = self.pack.data.training_dataset(read_rows(val["manifest"]), val["images"], validation=True)
        return super().train_dataloader(job, epoch)

    def build_optimizer(self):
        """Build Adam with a separate learning rate for each active head."""
        settings = self.config["train"]
        groups = [{"params": module.parameters(), "lr": settings[name + "_lr"]}
                  for name, module in self.model.items() if self.stage in {name, "joint"}]
        return torch.optim.Adam(groups)

    def on_epoch_start(self, epoch):
        """Set head modes and restore the recipe's running-statistics policy after validation."""
        self.epoch = epoch
        for name, module in self.model.items():
            module.train(self.stage in {name, "joint"})
            # Earlier KHAI runs kept the released running statistics throughout fine-tuning.
            if self.recipe_version == 1:
                for layer in module.modules():
                    if isinstance(layer, nn.BatchNorm2d):
                        layer.eval()

    def on_batch_start(self, epoch, position):
        """Seed dropout at the first batch of each epoch."""
        # A fresh DataLoader iterator draws a seed, including after resume.
        # Seed dropout after that draw so the first forward sees the same RNG.
        if position == 0:
            torch.manual_seed(self.config["seed"] + epoch)

    def _inputs(self, items, poses, head):
        """Build paired crops for training and validation using the checkpoint's recipe."""
        pairs = (render_pairs(item, group, head, training=self.recipe_version == 2)
                 for item, group in zip(items, poses))
        rendered, observed = zip(*pairs)
        return torch.cat(rendered), torch.cat(observed)

    def _loss_terms(self, items, epoch):
        """Means and their denominators: pose candidates and eligible ranking pairs."""
        seeds = torch.stack([_proposals(item, self.stage, self.config["seed"], epoch) for item in items])
        seeds = seeds.to(self.pack.device)
        target = torch.stack([item["pose"] for item in items]).to(seeds)
        diameter = seeds.new_tensor([item["mesh"]["diameter"] for item in items])
        scale = math.radians(20)
        zero = seeds.new_zeros(())
        pose_loss, pose_count = zero, 0
        poses = seeds
        if self.stage != "scorer":
            outputs = self.model.refiner(*self._inputs(items, seeds, "refiner"))
            pose_loss = refiner_loss(outputs, seeds, target, diameter, scale, rotation_weight=0.1,
                                     legacy_targets=self.recipe_version == 1)
            pose_count = seeds.shape[0] * seeds.shape[1]
            if self.stage == "refiner":
                return pose_loss, pose_count, zero, 0
            poses = apply_refinement(seeds, outputs, diameter, scale)
        rendered, observed = self._inputs(items, poses, "scorer")
        logits = self.model.scorer(rendered, observed, L=poses.shape[1])["score_logit"]
        errors = torch.stack([corresponding_add(group, gt, item["mesh"]["vertices"])
                              for group, gt, item in zip(poses, target, items)])
        ranking, pairs = scorer_loss(logits, errors, poses, target, margin=0.1, positive_angle_deg=10)
        return pose_loss, pose_count, ranking, pairs

    def training_step(self, sample):
        """Sum the refinement and ranking losses for one training batch."""
        # KHAI passes one dict for batch size one and a collated list otherwise.
        pose, _, ranking, _ = self._loss_terms([sample] if isinstance(sample, dict) else sample, self.epoch)
        return pose + ranking

    @torch.no_grad()
    def on_epoch_end(self, epoch, loss):
        """Compute validation losses over pose candidates and eligible ranking pairs when available."""
        if self.validation is None:
            return None
        self.model.eval()
        pose_sum = rank_sum = 0.
        candidates = pairs = 0
        for index in range(len(self.validation)):
            item = self.validation[index]
            pose, n, ranking, k = self._loss_terms([item], 0)
            k = int(k)
            candidates += n
            pairs += k
            pose_sum += pose.item() * n
            rank_sum += ranking.item() * k
        metrics = {}
        if candidates:
            metrics["refiner_loss"] = pose_sum / candidates
        if self.stage != "refiner":
            metrics["ranking_pairs"] = pairs
            if pairs:
                metrics["scorer_loss"] = rank_sum / pairs
        if self.stage == "refiner" or pairs:
            metrics["validation_loss"] = metrics.get("refiner_loss", 0.) + metrics.get("scorer_loss", 0.)
        return metrics

    def training_state(self):
        """Persist the recipe for observation crops, BatchNorm statistics, and pose targets."""
        return {"recipe_version": self.recipe_version}

    def load_training_state(self, state):
        """Restore the original recipe for unversioned checkpoints and the recorded version otherwise."""
        version = state.get("recipe_version", 1)
        if type(version) is not int or version not in (1, 2):
            raise ValueError(f"Unsupported FoundationPose training recipe version {version!r}")
        self.recipe_version = version

    def check_resume(self, previous):
        """Reject changes to the seed, dataset or training settings required for resuming."""
        for name in ("seed", "dataset"):
            if previous[name] != self.config[name]:
                raise ValueError(f"Cannot resume FoundationPose with a different {name}")
        for key in ("stage", "batch_size", "refiner_lr", "scorer_lr"):
            if previous["train"][key] != self.config["train"][key]:
                raise ValueError(f"Cannot resume FoundationPose with a different train.{key}")

    def save_checkpoint(self, path):
        """Save both heads together in the FoundationPose checkpoint format."""
        save_pair(self.model, path)


def main(argv=None):
    """Run the FoundationPose training operation from the command line."""
    operation_cli(Path(__file__).resolve().parents[1], "train", argv)


if __name__ == "__main__":
    main()
