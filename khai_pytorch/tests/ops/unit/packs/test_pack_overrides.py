# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""A pack slot replaced by an approved code bundle for one Job: the image publishes the slots and
their bases, an override that subclasses the pack's class replaces it, one that does not is refused,
and the checkpoint records what the Job applied."""

import json
from unittest.mock import patch

import pytest
import torch
from khai.core.cv.schema.code import bundle_digest
from khai.core.cv.validation import canonical_json
from khai.core.errors import ValidationError
from khai.op.code import OVERRIDE_REFUSED
from khai_pytorch.ops.components.trainer import Trainer
from khai_pytorch.ops.operations import TrainOp
from khai_pytorch.ops.pack import ModelPack, record_overrides
from khai_pytorch.ops.plugin import PLUGIN
from khai_pytorch.ops.runtime import bind
from khai_pytorch.ops.runtime.binding import OperationIO
from support import mgd_fixture_pack

SOURCE = (
    "from khai_pytorch.ops.components.trainer import Trainer\n\n\n"
    "class FocalTrainer(Trainer):\n    pass\n\n\nclass Unrelated:\n    pass\n"
)


def staged(tmp_path):
    document = {"schema": "khai.code-bundle.v1", "files": {"patch/loss.py": SOURCE}, "entry": "patch.loss:FocalTrainer",
                "purpose": "override", "lineage": {"author": "agent", "reason": "focal loss"}}
    sha256 = bundle_digest(document)
    (tmp_path / sha256).write_text(canonical_json(document))
    return sha256


def test_the_image_publishes_the_pack_slots_and_their_bases():
    assert dict(PLUGIN.pack_slots) == ModelPack.slots()


def test_an_override_replaces_the_slot_for_the_job_only_if_it_subclasses_it(tmp_path):
    sha256 = staged(tmp_path)
    pack = ModelPack({"id": "toy"}, tmp_path, {})
    pack.inputs_dir, pack.overrides = tmp_path, {"trainer": {"bundle": sha256, "class": "patch.loss:FocalTrainer"}}
    replaced = pack._component_class("trainer")
    assert issubclass(replaced, Trainer) and replaced.__name__ == "FocalTrainer"
    assert ModelPack({"id": "toy"}, tmp_path, {})._component_class("trainer") is Trainer  # other Jobs keep theirs
    pack.overrides = {"trainer": {"bundle": sha256, "class": "patch.loss:Unrelated"}}
    with pytest.raises(ValidationError) as raised:
        pack._component_class("trainer")
    assert raised.value.code == OVERRIDE_REFUSED


def test_the_native_job_carries_the_inputs_dir_a_bundle_resolves_against(tmp_path):
    """``run_native`` names the Job's staged inputs on the native Job it hands ``flows.run``: the
    pack resolves an ``overrides`` bundle in ``inputs_dir``. Without it the Job staged the bundle
    file but the pack reported ``overrides.<slot>: the Job staged no bundle``."""
    op = TrainOp(bind({"model": "mask-grounding-dino", "pack": str(mgd_fixture_pack(tmp_path)),
                       "config": {"device": "cpu"}, "options": {"binding_digest": "b" * 64}}))
    work, inputs = tmp_path / "work", tmp_path / "inputs"
    work.mkdir(), inputs.mkdir()
    seen = {}
    with patch("khai_pytorch.ops.runtime.operations.flows.run", lambda job: seen.update(job)):
        op.run_native(op.binding, OperationIO(work, work, work, mining=work, training=work, inputs=inputs))
    assert seen["inputs_dir"] == str(inputs)


def test_the_checkpoint_records_the_overrides_it_was_trained_with(tmp_path):
    applied = {"trainer": {"bundle": "a" * 64, "class": "patch.loss:FocalTrainer"}}
    checkpoint = tmp_path / "model.pth"
    torch.save({"state_dict": {"w": torch.zeros(1)}, "khai_model": "toy"}, checkpoint)
    record_overrides(checkpoint, applied)
    assert torch.load(checkpoint, weights_only=False)["khai_overrides"] == applied
    plain = tmp_path / "weights.pth"
    torch.save(torch.zeros(1), plain)
    record_overrides(plain, applied)
    assert json.loads((tmp_path / "weights.pth.overrides.json").read_text()) == applied
