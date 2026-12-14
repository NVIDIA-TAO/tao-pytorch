# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Regression checks for FoundationPose training and validation modes."""
from types import SimpleNamespace

import pytest
import torch
from khai_pytorch.ops.models.foundationpose.scripts import train
from khai_pytorch.ops.models.foundationpose.scripts.train import FoundationPoseTrainer
from torch import nn


@pytest.mark.parametrize("stage", ["refiner", "scorer", "joint"])
@pytest.mark.parametrize("resume_state", [None, {}, {"recipe_version": 1}, {"recipe_version": 2}],
                         ids=["fresh", "unversioned-resume", "legacy-resume", "current-resume"])
def test_crop_and_batch_norm_follow_training_recipe(stage, resume_state, monkeypatch):
    """Check crop selection, BatchNorm updates, and persisted settings for every stage and resume mode."""
    heads = nn.ModuleDict({name: nn.Sequential(nn.BatchNorm2d(1)) for name in ("refiner", "scorer")})
    trainer = FoundationPoseTrainer(SimpleNamespace(model=heads, config={"train": {"stage": stage}}))
    trainer.setup()
    if resume_state is not None:
        trainer.load_training_state(resume_state)
    version = 2 if resume_state is None else resume_state.get("recipe_version", 1)
    assert trainer.training_state() == {"recipe_version": version}
    trainer.validation = []
    batch = torch.arange(4, dtype=torch.float32).reshape(1, 1, 2, 2)

    def render(item, poses, head, *, training):
        """Capture the crop mode passed to the renderer for either head."""
        assert training == (version == 2)
        return batch, batch

    monkeypatch.setattr(train, "render_pairs", render)
    for epoch in range(2):
        trainer.on_epoch_start(epoch)
        for name, head in heads.items():
            active = stage in {name, "joint"}
            update_stats = version == 2 and active
            bn = head[0]
            assert head.training == active
            assert bn.weight.requires_grad == bn.bias.requires_grad == active
            assert bn.training == update_stats
            rendered, _ = trainer._inputs([None], [None], name)
            head(rendered)
            assert bn.num_batches_tracked.item() == (epoch + 1 if update_stats else 0)
            assert bool(bn.running_mean.ne(0).any()) == update_stats
        trainer.on_epoch_end(epoch, 0.)
        for name, head in heads.items():
            bn = head[0]
            assert not head.training and not bn.training
            before = {key: value.clone() for key, value in bn.named_buffers()}
            rendered, _ = trainer._inputs([None], [None], name)
            head(rendered + 10)
            for key, value in bn.named_buffers():
                assert torch.equal(value, before[key])


@pytest.mark.parametrize("version", [3, True])
def test_unknown_recipe_version_is_rejected(version):
    """Reject checkpoints with a recipe the trainer cannot reproduce."""
    trainer = FoundationPoseTrainer(SimpleNamespace(model=nn.ModuleDict(), config={"train": {"stage": "joint"}}))
    trainer.setup()
    with pytest.raises(ValueError, match="training recipe version"):
        trainer.load_training_state({"recipe_version": version})
