# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Evaluator: predictions scored by the shared task scorer, with per-sample measurements first-class.

Every model of a task is measured by the same ``task.score``/``task.metrics`` (the registered task scorer, ``khai_pytorch.scoring``) with
the same scoring options (class vocabulary, ignore index, ...), which the plan fixes for every candidate and the job
passes as ``scoring.options``, and the same scoring protocol (``scoring.coco``: the Job's decision values, resolved by
the host). So results are comparable and KHAI can recompute them from the saved measurements.
A model's evaluator may change how it predicts (``predictions``) and add diagnostic ``extra_metrics``; it can
never change how the task is scored.
"""
import math
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

from khai.op.api import Component, ScoringContext

from khai_pytorch.ops.names import StackOperation

Row = Mapping[str, Any]
PREDICT_PHASE = StackOperation.PREDICT   # the progress phase of a Job's predictions
SHARED_SCORING = frozenset({"task_options", "scoring_context", "measure", "metrics", "evaluate"})   # members a model may not override


class Evaluator(Component):
    """A pack's predictions scored by the shared task scorer. Subclasses override ``predictions`` and
    ``extra_metrics``, never the shared scoring (``SHARED_SCORING``).
    """

    def __init_subclass__(cls, **kwargs: Any) -> None:
        """Refuse a subclass that overrides the shared task scoring (``SHARED_SCORING``)."""
        super().__init_subclass__(**kwargs)
        overridden = SHARED_SCORING & set(vars(cls))
        if overridden:
            raise TypeError(f"{cls.__name__} may not override the shared task scoring ({', '.join(sorted(overridden))}); "
                            "override predictions() or extra_metrics() instead")

    @property
    def task_options(self) -> dict[str, Any]:
        """Scoring options validated by the task: the plan's (the Job's ``scoring.options``) when given, else the pack
        config's ``task_options`` (standalone use of one pack).
        """
        planned = self.resolved.task_options()
        return self.task.options(planned if planned is not None else self.config.get("task_options"))

    def scoring_context(self, image_root: str | Path | None = None) -> ScoringContext:
        """How this pack's predictions are scored: the image root, the task options and the Job's decision values."""
        return ScoringContext(image_root, self.task_options, self.resolved)

    def predictions(self, rows: Sequence[Row], image_root: str | Path) -> list[Any]:
        """One prediction per row, in row order (each row ticks the Job's progress)."""
        return [self.pack.predict(row, image_root) for row in self.progress.each(PREDICT_PHASE, rows)]

    def measure(self, rows: Sequence[Row], image_root: str | Path,
                predictions: Sequence[Any] | None = None) -> list[dict[str, Any]]:
        """One measurement per row, in row order (tasks such as retrieval score the dataset as a whole)."""
        predictions = self.predictions(rows, image_root) if predictions is None else predictions
        return self.task.score_all(rows, predictions, self.scoring_context(image_root))

    def extra_metrics(self, measurements: Sequence[Mapping[str, Any]]) -> dict[str, float]:
        """Optional model diagnostics, reported beside the task metric."""
        return {}

    def metrics(self, measurements: Sequence[Mapping[str, Any]]) -> dict[str, float]:
        """The task's metrics plus this model's extra diagnostics; every value must be a finite number."""
        values = dict(self.task.metrics(measurements, self.scoring_context()))
        extra = self.extra_metrics(measurements)
        if set(extra) & set(values):
            raise ValueError(f"{self.model_id} extra metrics may not redefine task metrics {sorted(set(extra) & set(values))}")
        values.update(extra)
        if any(not isinstance(v, (int, float)) or not math.isfinite(v) for v in values.values()):
            raise ValueError("Evaluation produced a nonfinite or nonnumeric metric")
        return values

    def evaluate(self, rows: Sequence[Row], image_root: str | Path) -> dict[str, Any]:
        """``{"measurements": [...], "metrics": {...}, "predictions": [...]}`` for ``rows`` (``predictions``: the
        model's, one per row, in row order).
        """
        predictions = self.predictions(rows, image_root)
        measurements = self.measure(rows, image_root, predictions)
        return {"measurements": measurements, "metrics": self.metrics(measurements), "predictions": predictions}
