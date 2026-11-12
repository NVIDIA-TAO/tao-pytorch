# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""The model stack's native flows: ``predict``, ``evaluate``, ``train``, ``infer`` and ``export`` on a bound
``ModelPack`` (``khai.op.plugins``' dispatch table points at them).
"""

from collections.abc import Mapping
from pathlib import Path
from typing import Any

from khai.core.cv.loading import load
from khai.core.cv.validation import atomic_json
from khai_pytorch.ops.pack import ModelPack
from khai.op.components.data import read_rows, write_jsonl
from khai.op.flows import EXPORT_METADATA, MEASUREMENTS, PREDICTIONS, checkpoint_inside, require
from khai_pytorch.ops.components.trainer import TrainingJob
from khai.op import tasks

__all__ = ["evaluate", "export", "infer", "predict", "train"]


Job = Mapping[str, Any]
def predict(pack: ModelPack, job: Job, output: Path) -> dict[str, Any]:
    """Per-sample measurements of the dataset (no metrics)."""
    require(job, "dataset")
    rows = read_rows(job["dataset"]["manifest"])
    atomic_json(output / MEASUREMENTS, pack.evaluator.measure(rows, job["dataset"]["images"]))
    return {"measurements": MEASUREMENTS}


def evaluate(pack: ModelPack, job: Job, output: Path) -> dict[str, Any]:
    """Per-sample measurements and the task's metrics."""
    require(job, "dataset")
    rows = read_rows(job["dataset"]["manifest"])
    evaluation = pack.evaluator.evaluate(rows, job["dataset"]["images"])
    atomic_json(output / MEASUREMENTS, evaluation["measurements"])
    return {"measurements": MEASUREMENTS, "metrics": evaluation["metrics"]}


def train(pack: ModelPack, job: Job, output: Path) -> dict[str, Any]:
    """Fine-tune on the training set; the checkpoint path is relative to ``output``, and the experiment tracker's run
    (``tracking/run.json``), when the experiment enables one, is ``tracking``.
    """
    require(job, "training")
    rows = read_rows(job["training"]["manifest"])
    produced = pack.train(TrainingJob(rows, job["training"]["images"], output, job.get("epochs"), job.get("validation")))
    result = {"checkpoint": checkpoint_inside(output, produced)}
    run = _tracked_run(output)
    return {**result, "tracking": run} if run is not None else result


def _tracked_run(output: Path) -> dict[str, Any] | None:
    """The tracking run a training recorded in ``output``, or None (``khai_pytorch.ops.lightning.loggers``)."""
    return load("khai_pytorch.ops.lightning.loggers:tracked_run")(output)


def infer(pack: ModelPack, job: Job, output: Path) -> dict[str, Any]:
    """One prediction per dataset row in the task's format (``predictions.jsonl``: each row's identity and its
    serialized prediction); annotations are neither needed nor scored.
    """
    require(job, "dataset")
    task = tasks.get(pack.manifest["tasks"][0])
    rows = read_rows(job["dataset"]["manifest"])
    predictions = pack.evaluator.predictions(rows, job["dataset"]["images"])
    write_jsonl(output / PREDICTIONS, ({**task.describe(row), **task.serialize(prediction)}
                                       for row, prediction in zip(rows, predictions)))
    return {"predictions": PREDICTIONS, "count": len(rows)}


def export(pack: ModelPack, job: Job, output: Path) -> dict[str, Any]:
    """The loaded model's deployable graphs (the experiment's ``export`` section) and ``export.json``; paths are
    relative to ``output``.
    """
    files = pack.export(output)
    return {"exported": [Path(path).resolve().relative_to(output.resolve()).as_posix() for path in files],
            "export_metadata": EXPORT_METADATA}
