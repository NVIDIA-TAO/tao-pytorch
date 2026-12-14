# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""The model stack's native flows: ``predict``, ``evaluate``, ``train``, ``infer`` and ``export`` on a bound
``ModelPack`` (``khai.op.plugins``' dispatch table points at them).
"""

from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

import numpy as np
from khai.core.cv.loading import load
from khai.core.cv.validation import atomic_json
from khai.op.components.data import read_rows, write_jsonl
from khai.op.flows import (
    EMBEDDINGS,
    EXPORT_METADATA,
    MEASUREMENTS,
    PREDICTIONS,
    checkpoint_inside,
    require,
)

from khai_pytorch.ops.components.inferencer import prediction_serializer
from khai_pytorch.ops.components.trainer import TrainingJob
from khai_pytorch.ops.pack import ModelPack

__all__ = ["evaluate", "export", "infer", "predict", "train"]


Job = Mapping[str, Any]
def predict(pack: ModelPack, job: Job, output: Path) -> dict[str, Any]:
    """Per-sample measurements of the dataset (no metrics)."""
    require(job, "dataset")
    rows = read_rows(job["dataset"]["manifest"])
    atomic_json(output / MEASUREMENTS, pack.evaluator.measure(rows, job["dataset"]["images"]))
    return {"measurements": MEASUREMENTS}


def evaluate(pack: ModelPack, job: Job, output: Path) -> dict[str, Any]:
    """Per-sample measurements and the task's metrics; when the predictions are embeddings, also each row's unit
    vector (``embeddings``, in row order), so the dataset's analysis and mining need not encode it again.
    """
    require(job, "dataset")
    rows = read_rows(job["dataset"]["manifest"])
    evaluation = pack.evaluator.evaluate(rows, job["dataset"]["images"])
    atomic_json(output / MEASUREMENTS, evaluation["measurements"])
    result = {"measurements": MEASUREMENTS, "metrics": evaluation["metrics"]}
    vectors = _unit_embeddings(evaluation["predictions"])
    if vectors is not None:
        np.save(output / EMBEDDINGS, vectors, allow_pickle=False)
        result["embeddings"] = EMBEDDINGS
    return result


def _unit_embeddings(predictions: Sequence[Any]) -> np.ndarray | None:
    """The predictions' ``embedding`` vectors at unit length (float32, one row each), or None unless every prediction
    is an embedding.
    """
    if not predictions or not all(isinstance(p, Mapping) and "embedding" in p for p in predictions):
        return None
    vectors = np.stack([np.asarray(p["embedding"], dtype=np.float64) for p in predictions])
    norms = np.linalg.norm(vectors, axis=1, keepdims=True)
    if not np.isfinite(vectors).all() or np.any(norms == 0):
        raise ValueError("Embeddings must be finite nonzero vectors")
    return (vectors / norms).astype(np.float32)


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
    serialize = prediction_serializer(pack)
    rows = read_rows(job["dataset"]["manifest"])
    predictions = pack.evaluator.predictions(rows, job["dataset"]["images"])
    write_jsonl(output / PREDICTIONS, (serialize(row, prediction)
                                       for row, prediction in zip(rows, predictions)))
    return {"predictions": PREDICTIONS, "count": len(rows)}


def export(pack: ModelPack, job: Job, output: Path) -> dict[str, Any]:
    """The loaded model's deployable graphs (the experiment's ``export`` section) and ``export.json``; paths are
    relative to ``output``.
    """
    files = pack.export(output)
    return {"exported": [Path(path).resolve().relative_to(output.resolve()).as_posix() for path in files],
            "export_metadata": EXPORT_METADATA}
