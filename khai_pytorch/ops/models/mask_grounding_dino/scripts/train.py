# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Fine-tune Mask Grounding DINO on annotated expressions.

    khai-op train --model mask-grounding-dino --checkpoint model.pth --data annotations.jsonl --images images/ --output out/ [--epochs 5]

The loop (sample order, gradient accumulation, clipping, logging) is the core
Trainer's. This model supplies: Hungarian matching + set criterion with the TAO
loss weights, AdamW with a separate backbone learning rate, gradient clipping, and
the epochs, effective batch size and learning rates from ``train_env`` (``KHAI_DEFT_*``).
Defaults: ``khai_pytorch/config/models/mask_grounding_dino/experiment.yaml`` (``train``, ``train_env``).
"""
from pathlib import Path

import torch

from khai_pytorch.ops.components.trainer import Trainer
from khai_pytorch.ops.scripts import operation_cli
from khai_pytorch.ops.models.mask_grounding_dino.model import forward
from khai_pytorch.ops.models.mask_grounding_dino.model.loss.criterion import SetCriterion
from khai_pytorch.ops.models.mask_grounding_dino.model.loss.matcher import HungarianMatcher

PACK = Path(__file__).resolve().parents[1]
LOSSES = ['labels', 'boxes', 'masks', 'rela']   # the set criterion's loss terms (its code names)


class MgdTrainer(Trainer):
    """TAO's set criterion and AdamW with a separate backbone learning rate; the core Trainer owns the loop."""

    @property
    def clip_norm(self):
        """Max gradient norm: the config's ``train.clip_norm``."""
        return float(self.config['train']['clip_norm'])

    def default_epochs(self):
        """Epochs when the job requests none: ``train_env.KHAI_DEFT_EPOCHS``."""
        return int(self.config['train_env']['KHAI_DEFT_EPOCHS'])

    def accumulation_steps(self):
        """Samples per optimizer step (the effective batch size): ``train_env.KHAI_DEFT_BATCH_SIZE``."""
        return int(self.config['train_env']['KHAI_DEFT_BATCH_SIZE'])

    def setup(self):
        """Attach the Hungarian matcher, build the set criterion and make every parameter trainable."""
        train = self.config['train']
        matcher = HungarianMatcher(**train['matcher'])
        self.model.set_matcher(matcher)
        self.criterion = SetCriterion(matcher, focal_alpha=train['focal_alpha'], focal_gamma=train['focal_gamma'],
                                      losses=LOSSES).to(self.pack.device)
        for parameter in self.model.parameters():
            parameter.requires_grad_(True)

    def build_optimizer(self):
        """AdamW with ``train.weight_decay``: the backbone at ``KHAI_DEFT_BACKBONE_LEARNING_RATE``, the rest at
        ``KHAI_DEFT_LEARNING_RATE``.
        """
        env = self.config['train_env']
        return torch.optim.AdamW([
            {'params': [p for n, p in self.model.named_parameters() if '.backbone.' not in n], 'lr': float(env['KHAI_DEFT_LEARNING_RATE'])},
            {'params': [p for n, p in self.model.named_parameters() if '.backbone.' in n], 'lr': float(env['KHAI_DEFT_BACKBONE_LEARNING_RATE'])}],
            weight_decay=float(self.config['train']['weight_decay']))

    def training_step(self, sample):
        """One expression's set-criterion losses weighted by ``train.loss_weights``: a term takes the weight of its name
        without the last ``_suffix`` (auxiliary outputs), else of its full name, else 0.
        """
        tensor, target, _, _ = sample
        outputs, tokenized = forward(self.model, tensor, target, True)
        losses = self.criterion(outputs, [target], [target['cap_list']], [target['caption']], tokenized)
        weights = self.config['train']['loss_weights']
        return sum(value * weights.get(name.rsplit('_', 1)[0], weights.get(name, 0)) for name, value in losses.items())

    def save_checkpoint(self, path):
        """Write the state dict, the model id and the ``model`` configuration to ``path``."""
        torch.save({'state_dict': self.model.state_dict(), 'khai_model': 'mask-grounding-dino',
                    'model_config': self.config.get('model', {})}, path)


def main(argv=None):
    """Command line for ``train`` (KHAI's shared flow); prints the result."""
    operation_cli(PACK, "train", argv)


if __name__ == '__main__':
    main()
