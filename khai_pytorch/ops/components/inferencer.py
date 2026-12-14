# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Inferencer: one sample -> the task's prediction format.

Template method ``predict``: ``preprocess`` (the DataModule by default) ->
``forward`` -> ``postprocess``, all inside ``context()`` (``torch.inference_mode``
for PyTorch packs). Subclasses implement ``forward`` and ``postprocess``; the
prediction format is defined by the task (see ``khai.op.tasks``).
"""
import contextlib
from collections.abc import Mapping
from pathlib import Path
from typing import Any

from khai.op import tasks
from khai.op.components.base import Component, UnsupportedOperation

Row = Mapping[str, Any]


def prediction_serializer(pack):
    """Use the registered task format, falling back to the pack for unregistered prediction profiles."""
    profile = pack.manifest["tasks"][0]
    if profile not in tasks.TASKS and callable(getattr(pack, "serialize_prediction", None)):
        return pack.serialize_prediction
    task = tasks.get(profile)
    return lambda row, prediction: {**task.describe(row), **task.serialize(prediction)}


class Inferencer(Component):
    """One sample's prediction: ``preprocess`` -> ``forward`` -> ``postprocess`` inside ``context()``; subclasses
    implement ``forward`` and ``postprocess``.
    """

    def context(self) -> contextlib.AbstractContextManager:
        """Wraps one prediction; PyTorch packs return ``torch.inference_mode()``."""
        return contextlib.nullcontext()

    def preprocess(self, row: Row, image_root: str | Path) -> Any:
        """Model inputs for one row (the DataModule's sample, without annotations)."""
        return self.pack.data.load_sample(row, image_root)

    def forward(self, inputs: Any) -> Any:
        """Raw model outputs for ``inputs``."""
        raise UnsupportedOperation(f"{self.model_id} does not implement Inferencer.forward")

    def postprocess(self, outputs: Any, inputs: Any, row: Row) -> Any:
        """Turn raw model outputs into the task prediction (thresholds belong here)."""
        raise UnsupportedOperation(f"{self.model_id} does not implement Inferencer.postprocess")

    def predict(self, row: Row, image_root: str | Path) -> Any:
        """One row's prediction in the task's format."""
        with self.context():
            inputs = self.preprocess(row, image_root)
            return self.postprocess(self.forward(inputs), inputs, row)
