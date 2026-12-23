# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Task adapters: run any task of ``khai.op.tasks`` through the DEFT loop.

The packs' task registry defines everything the Job components need, in pure Python: the annotation contract (the
dataset format), metric definitions and scoring (recomputed here from saved measurements, so results are
verified without PyTorch), and the installed analyzer's failure kinds (empty in a model-only image). Recomputed
metrics must equal reported ones within the Job's tolerance (``scoring.tolerance``: the same scoring code ran on
both sides, so only float rounding differs). The analyzer component itself is the data stack's.
"""
import json
from collections.abc import Mapping, Sequence
from functools import cache
from pathlib import Path
from typing import Any

from khai.core.cv.api import ArtifactSchema
from khai.op.api import tasks
from khai.op.api import ScoringContext
from khai.op.api import Artifacts, Snapshot, get_format


class TaskAdapter:
    """What the pack's Job components (``PackModelSpec``) need from one task profile: data format, metrics and result
    reading.
    """

    def __init__(self, profile: str) -> None:
        self.task = tasks.get(profile)
        self.profile = profile
        self.data_format = get_format(self.task.profile.annotation.data_format)
        primary = self.task.profile.primary_metric
        self.metric = {"id": primary.id, "direction": primary.direction, "unit": primary.unit,
                       "bounds": list(primary.bounds), "protocol": self.task.protocol}  # None: unbounded side.
        self.metrics = tuple(m.id for m in self.task.profile.metrics)
        self.failure_kinds = self.task.failure_kinds

    def _records(self, data: Snapshot, measurements: Sequence[Mapping[str, Any]]) -> list[dict[str, Any]]:
        """``{sample_id, row, measurement}`` per dataset row; raises ValueError unless the measurements cover the
        dataset exactly, in dataset order.
        """
        if len(data[1]) != len(measurements):
            raise ValueError("Worker measurements do not cover the dataset exactly")
        records = []
        for (key, row), measurement in zip(data[1].items(), measurements):
            if "sample_id" in measurement and measurement["sample_id"] != key:
                raise ValueError("Worker measurements are not in dataset order")
            records.append({"sample_id": key, "row": row, "measurement": measurement})
        return records

    def _metrics(self, measurements: Sequence[Mapping[str, Any]], context: ScoringContext) -> dict[str, float]:
        """The task's scoring of ``measurements``, the profile's metrics only."""
        values = self.task.metrics(measurements, context)
        return {key: values[key] for key in self.metrics}

    def read_measurements(self, path: Path, data: Snapshot,
                          artifacts: Artifacts) -> tuple[list[dict[str, Any]], dict[str, Any], list[dict[str, Any]]]:
        """A worker's saved measurements, stored as prediction evidence: ``(records, predictions_ref, measurements)``.

        Records join each measurement to its dataset row (the analyzer's input).
        """
        measurements = json.loads(path.read_text())
        records = self._records(data, measurements)
        return records, artifacts.put_file(path, ArtifactSchema.PREDICTIONS), measurements

    def read_predictions(self, path: Path, data: Snapshot,
                         artifacts: Artifacts) -> tuple[list[dict[str, Any]], dict[str, Any], list[dict[str, Any]]]:
        """A worker's saved ``predictions.jsonl`` (one serialized prediction per dataset row, no ground truth),
        stored as prediction evidence: ``(records, predictions_ref, rows)`` in ``read_measurements``' shape.
        """
        rows = [json.loads(line) for line in path.read_text().splitlines() if line.strip()]
        records = self._records(data, rows)
        return records, artifacts.put_file(path, ArtifactSchema.PREDICTIONS), rows

    def checked_metrics(self, measurements: Sequence[Mapping[str, Any]], reported: Mapping[str, float],
                        context: ScoringContext) -> dict[str, float]:
        """The task's own scoring of ``measurements`` (outside the model's code) with ``context``'s options and
        decision values; raises unless ``reported`` agrees within the Job's tolerance.
        """
        metrics = self._metrics(measurements, context)
        if not context.resolved.tolerance().agree(metrics, reported):
            raise ValueError("Worker metrics differ from the task scoring of its own measurements")
        return metrics

    def recompute_metrics(self, measurements: Sequence[Mapping[str, Any]], data: Snapshot,
                          context: ScoringContext) -> dict[str, float]:
        """The task's metrics of saved measurements, which must cover ``data`` in dataset order."""
        self._records(data, measurements)
        return self._metrics(measurements, context)

    def delivery(self, data: Snapshot) -> dict[str, Any]:
        """Delivery-manifest fields: the data format and how to preprocess."""
        return {"label_map": None, "preprocessing": {"format": self.data_format.name,
                "configuration": "Use the bound pack configuration and saved evaluator protocol"}}


@cache
def task_adapter(profile: str) -> TaskAdapter:
    """The (cached) adapter of one task profile."""
    return TaskAdapter(profile)
