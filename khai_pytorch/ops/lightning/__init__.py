# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""PyTorch Lightning under the core ``Trainer`` component: every pack trains through one Lightning loop.

A pack keeps writing the same ``Trainer`` hooks (``build_optimizer``, ``training_step``, ``save_checkpoint`` ...);
``Trainer.fit`` hands them to this package, which owns the loop:

* ``module``: ``KhaiLightningModule``, the ``LightningModule`` wrapping a pack's ``Trainer`` (accumulation with an
  exact last group, clipping, non-finite guards, the LR schedule, per-epoch records, the Job's progress and cancel);
* ``data``: the default training ``DataLoader`` (the trainer's seeded epoch order, sharded across ranks);
* ``training``: ``fit`` (one process or one torchrun rank): ``pl.Trainer`` from the pack's settings, epoch-boundary
  ``resume.ckpt``, loggers, ``model.pth`` and ``training.json``;
* ``launch`` / ``rank``: several local processes for one Job (``torchrun`` under the Job's process, which keeps the
  Job's only progress writer and its cancel);
* ``loggers``: experiment tracking (Weights & Biases) from the experiment's ``wandb`` section.

Importing ``khai_pytorch.ops.lightning`` imports nothing heavy; its modules import ``pytorch_lightning`` (the ``train``
extra).
"""
