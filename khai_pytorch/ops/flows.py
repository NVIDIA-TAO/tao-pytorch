# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""The model stack's native flows: ``predict``, ``evaluate``, ``train``, ``infer``, ``export``, ``embed`` and
``score`` on a bound ``ModelPack`` (``khai.op.plugins``' dispatch table points at them). What a model-free
operation of another stack needs from the model is written as files: ``predict`` saves the measurements gap
analysis reads, ``infer`` the predictions pseudo-labelling reads, ``embed`` and ``score`` what mining selects from.
"""

import re
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

import numpy as np
from khai.core.cv.api import load
from khai.core.cv.api import atomic_json
from khai.op.api import tasks
from khai.op.api import read_rows, write_jsonl
from khai.op.api import EmbeddingFiles, EmbeddingSource, write_embeddings
from khai.op.api import EMBEDDINGS, EMBEDDINGS_METADATA, EXPORT_METADATA, MEASUREMENTS, MINING_SCORES, PREDICTIONS, SAMPLE_IDS, checkpoint_inside, require
from khai.op.api import QUERY_SAMPLE_IDS, ScoreFiles, write_scores

from khai_pytorch.ops.components.trainer import TrainingJob
from khai_pytorch.ops.pack import ModelPack, RowSet, ScoreRequest

__all__ = ["embed", "evaluate", "export", "infer", "predict", "score", "train"]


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


def embed(pack: ModelPack, job: Job, output: Path) -> dict[str, Any]:
    """The dataset's embeddings in the model's own space, written in the ``khai/embeddings@1`` form (the float32
    matrix, the sample ids of its rows and the metadata naming the space, the model and the staged checkpoint's
    sha256: ``khai.op.embeddings``) for a model-free ``mine`` or a dataset's columnar embeddings.
    ``options.text_field`` embeds each row's text of that field as a text query (a paired training row's caption),
    whatever its role or image.
    """
    require(job, "dataset")
    rows = read_rows(job["dataset"]["manifest"])
    text_field = (job.get("options") or {}).get("text_field")
    if text_field is not None:
        rows = [_text_row(row, text_field) for row in rows]
    vectors = pack.embedder.embed(rows, job["dataset"]["images"])
    space = pack.embedder.embedding_space()
    write_embeddings(vectors, EmbeddingFiles.inside(output),
                     EmbeddingSource(space, job.get("model") or None, _staged_sha256(job.get("checkpoint"))))
    return {"embeddings": EMBEDDINGS, "sample_ids": SAMPLE_IDS, "embeddings_metadata": EMBEDDINGS_METADATA,
            "embedding_space": space, "count": len(vectors)}


def _staged_sha256(path: str | None) -> str | None:
    """The sha256 a staged input is named by (``inputs/<sha256>``), or None for a path named otherwise."""
    name = Path(path).name if path else ""
    return name if re.fullmatch(r"[0-9a-f]{64}", name) else None


def _text_row(row: Mapping[str, Any], field: str) -> dict[str, Any]:
    """``row`` as a text query on its ``field``: ``{"sample_id", "text"}``; ``ValueError`` when the field's text is
    missing or empty.
    """
    text = row.get(field)
    if not isinstance(text, str) or not text.strip():
        raise ValueError(f"embed options.text_field {field!r} needs a nonempty text on every row")
    return {"sample_id": row["sample_id"], "text": text}


def _seed_rows(pack: ModelPack, rows: Sequence[Mapping[str, Any]], sample_ids: Sequence[str]) -> list[Mapping[str, Any]]:
    """The proxy rows ``sample_ids`` names, in manifest order; ``ValueError`` when one of them is not a proxy row."""
    task = tasks.get(pack.manifest["tasks"][0])
    wanted = set(sample_ids)
    seeds = [row for row in rows if task.sample_id(row) in wanted]
    if {task.sample_id(row) for row in seeds} != wanted:
        raise ValueError("Failure queries are absent from the proxy dataset")
    return seeds


def score(pack: ModelPack, job: Job, output: Path) -> dict[str, Any]:
    """Hybrid mining's model half: the mining scores of the pool for the failing proxy rows that
    ``options.query_sample_ids`` names, written as the scores document and its two embedding matrices
    (``khai.op.mining``) for a model-free ``select``. ``options.policy`` overrides the Job's mining params and
    ``options.exclude`` lists pool sample ids to skip.
    """
    require(job, "dataset", "pool")
    options = job.get("options", {})
    if QUERY_SAMPLE_IDS not in options:
        raise ValueError(f"score requires options.{QUERY_SAMPLE_IDS} (the failing proxy sample ids)")
    seeds = _seed_rows(pack, read_rows(job["dataset"]["manifest"]), options[QUERY_SAMPLE_IDS])
    pool = read_rows(job["pool"]["manifest"])
    batch = pack.score(ScoreRequest(RowSet(seeds, job["dataset"]["images"]), RowSet(pool, job["pool"]["images"]),
                                    options.get("policy", {}), options.get("exclude", ())))
    write_scores(batch, ScoreFiles.inside(output))
    return {"scores": MINING_SCORES, "embedding_space": batch.embedding_space, "count": len(batch.candidates)}
