# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""The model gear's Job-starting step builders: the component and request each one adds, and the slot it gives."""
from types import SimpleNamespace

from khai.core.cv.vocab import Slot

from khai_pytorch.gear.steps import export

CHECKPOINT = {"uri": "file:///quantized", "sha256": "a" * 64, "schema": "model-checkpoint-quantized"}


class Plan:
    """A plan being built: the bound model, the slots so far, and what the builder added and gave."""

    def __init__(self, **slots):
        self.binding = SimpleNamespace(model="siglip2-pas")
        self.slots, self.added, self.given = dict(slots), [], []

    def add(self, step_id, job, stops=()):
        self.added.append((step_id, job, list(stops)))

    def give(self, slot, step_id, *path):
        self.given.append((slot, step_id, path))


def test_export_runs_the_bound_models_export_on_the_slot_it_names_and_gives_the_exported_slot():
    plan = Plan(checkpoint=CHECKPOINT)
    export(plan, "export", {"of": "checkpoint"})
    assert plan.added == [
        ("export", ("export.siglip2-pas", {"schema_version": 1, "checkpoint": CHECKPOINT}), [])
    ]
    assert plan.given == [(Slot.EXPORTED, "export", ())]
