# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""The model stack's Job components: ``PredictOp``, ``EvaluateOp``, ``TrainOp`` and ``ExportOp`` (one model
binding's native run), built on the runtime's ``ModelOperation``. ``OPERATION_COMPONENTS`` maps each operation to its class.
"""

from collections.abc import Iterable, Mapping
from dataclasses import dataclass, replace
import json
from pathlib import Path
import shutil
from typing import Any

from khai.op.documents import SCHEMA_VERSION
from khai.core.cv.config.tuning import as_config, check_overrides
from khai.core.cv.schema.packs import OutputFile
from khai.core.cv.vocab import ArtifactSchema, ComponentKind, Operation, Role
from khai.op.components.data import read_jsonl
from khai.op.datasets import (
    DatasetKind, Placement, Snapshot, dataset_rows, get_format, materialize_dataset, require_disjoint,
)
from khai.op.jobs.binding import NativeRun, OperationIO, PackBinding, ScoredData
from khai.op.jobs.operations import Coverage, Invocation, ModelOperation
from khai.op.loader import merge, pack_config


@dataclass(frozen=True)
class Trained:
    """What a training operation produced: the checkpoint file, the sample ids it trained on and its provenance."""

    checkpoint: Path
    sample_ids: Iterable[str]
    provenance: dict[str, Any]


class _ScoringOperation(ModelOperation):
    """An operation that runs the model over one dataset snapshot and collects its measurements."""

    def _run_on_dataset(self, call: Invocation,
                        role: str) -> tuple[Snapshot, tuple[list[dict], dict, list, dict | None, dict | None]]:
        """``(snapshot, (records, predictions, assets, metrics, embeddings))`` of the native run on the request's
        ``dataset``.
        """
        binding = self.binding
        data = dataset_rows(call.artifacts, call.request["dataset"], role)
        dataset = self._materialize(call, "dataset", role)
        scoring, resolved = call.request.get("scoring"), call.context.resolved
        self.run_native(binding, OperationIO(call.workspace, call.output, call.checkpoint, dataset=dataset, scoring=scoring,
                                             resolved=resolved))
        return data, binding.spec.collect(binding, NativeRun(self.operation, call.output),
                                          ScoredData(call.artifacts, data, scoring, resolved))


def analysis_request(binding: Any, call: Invocation, data: Snapshot, records: list[dict], predictions: dict,
                     embeddings: dict | None = None) -> dict[str, Any]:
    """The gap analyzer's request about the proxy ``data`` the call scored, without its records (they are the context's
    dataset rows joined with its ``predictions``); ``embeddings``: the rows' vectors, named in the context when given.
    """
    options, extra = binding.spec.analysis_request(binding, data, records)
    context = {"dataset_role": Role.PROXY, "checkpoint": call.request["checkpoint"],
               "dataset": data[0]["files"][data[0]["manifest"]], "predictions": predictions,
               "protocol": binding.spec.metric["protocol"], "snapshot": call.request["dataset"], **extra}
    if embeddings is not None:
        context["embeddings"] = embeddings
    return {"schema_version": SCHEMA_VERSION, "task_profile": binding.profile, **options, "context": context}


class PredictOp(_ScoringOperation):
    """Predict on the proxy snapshot and emit the model analyzer's request."""

    operation, kind = Operation.PREDICT, ComponentKind.INFERENCER

    def execute(self, call: Invocation) -> dict[str, Any]:
        """Predict on the proxy snapshot: the predictions, the gap analyzer's request and the provenance. The request's
        context names the proxy snapshot itself (``snapshot``), so the analysis is staged with its images: a gap analysis
        that looks at them (``astra_attribute``) reads them from it.
        """
        request = call.request
        data, (records, predictions, assets, _, _) = self._run_on_dataset(call, Role.PROXY)
        analysis = analysis_request(self.binding, call, data, records, predictions)
        return {"schema_version": SCHEMA_VERSION, "analysis_request": {**analysis, "records": records},
                "predictions": predictions, "assets": assets,
                "provenance": self.provenance(call, Coverage(request["dataset"], Role.PROXY, len(data[1])))}


class EvaluateOp(_ScoringOperation):
    """Measure a checkpoint on a validation or benchmark snapshot."""

    operation, kind = Operation.EVALUATE, ComponentKind.EVALUATOR

    def execute(self, call: Invocation) -> dict[str, Any]:
        """Measure the checkpoint on the request's snapshot: the metrics, protocol, predictions, the model's embedding
        of each row (None when its predictions are not embeddings) and provenance. On the proxy it also returns the gap
        analyzer's request, its records by reference (the dataset and the predictions), so a round analyzes and mines
        from this evaluation without predicting again.
        """
        request = call.request
        role = request["dataset_role"]
        data, (records, predictions, assets, metrics, embeddings) = self._run_on_dataset(call, role)
        provenance = self.provenance(call, Coverage(request["dataset"], role, len(data[1])))
        if request.get("scoring") is not None:
            provenance["scoring"] = request["scoring"]
        result = {"schema_version": SCHEMA_VERSION, "metrics": metrics, "protocol": self.binding.spec.metric["protocol"],
                  "predictions": predictions, "assets": assets, "provenance": provenance, "embeddings": embeddings}
        if role == Role.PROXY:
            result["analysis_request"] = analysis_request(self.binding, call, data, records, predictions, embeddings)
        return result


# The trainer's files a train step keeps beside its checkpoint, with their object schemas: its per-epoch log and its
# epoch-boundary training state (a later run resumes from it). The Job's workspace is deleted when it ends.
KEPT_FILES = ((OutputFile.TRAINING_LOG, ArtifactSchema.JSON), (OutputFile.TRAINING_STATE, ArtifactSchema.TRAINING_STATE))


class TrainOp(ModelOperation):
    """Fine-tune a bound model on an exact, unchanged selection from the mining pool, or on a whole ``training``
    snapshot (the ``train`` workflow); with either, also on the request's synthetic sets (``generated``: the plan's
    generator results, rows that are never pool rows).
    """

    operation, kind = Operation.TRAIN, ComponentKind.TRAINER

    def execute(self, call: Invocation) -> dict[str, Any]:
        """Fine-tune on the request's ``training`` snapshot, or on its exact ``selection`` from the mining pool: the new
        checkpoint, the trained sample ids and the provenance. Raises ValueError unless the selection holds the pool's
        unchanged annotations and the training data is disjoint from the validation set.
        """
        request = call.request
        binding = self._tuned(request)
        if "training" in request:
            return self._train_on_snapshot(call, binding)
        if "pool" not in request or "selection" not in request:
            raise ValueError("Training needs either a training snapshot or a pool selection")
        artifacts = call.artifacts
        pool = dataset_rows(artifacts, request["pool"], Role.MINING_POOL)
        validation_rows = dataset_rows(artifacts, request["validation"], Role.PROXY)  # train-time validation = proxy
        require_disjoint(pool, validation_rows)
        selected, sets = request["selection"], self._generated_sets(request)
        if selected["pool"] != request["pool"] or (selected["count"] < 1 and not sets):
            raise ValueError("Training requires a nonempty selection from the declared pool, or synthetic rows")
        training = artifacts.path(selected["training_manifest"])
        ids = selected["sample_ids"]
        if len(ids) != len(set(ids)) or len(ids) != selected["count"] or read_jsonl(training) != [pool[1].get(key) for key in ids]:
            raise ValueError("Training selection must contain exact unchanged pool annotations")
        mining = self._materialize(call, "pool", Role.MINING_POOL)
        validation = self._materialize(call, "validation", Role.PROXY)
        training, synthetic = self._with_generated(call, sets, (pool, validation_rows), mining, training)
        epochs = self._requested_epochs(request)
        candidate = self._train(call, binding, OperationIO(call.workspace, call.output, call.checkpoint, mining=mining,
                                                         validation=validation, training=training, epochs=epochs))
        provenance = {**self.provenance(call, Coverage(request["pool"], Role.MINING_POOL, len(ids))),
                      "validation": request["validation"], "training_manifest": selected["training_manifest"],
                      **self._generated_provenance(sets),
                      **({"epochs": epochs} if epochs is not None else {}),
                      **self._tuning(request)}
        return self._result(call, Trained(candidate, [*ids, *synthetic], provenance))

    def _train_on_snapshot(self, call: Invocation, binding: PackBinding) -> dict[str, Any]:
        """The ``train`` workflow: fine-tune on a whole ``training`` snapshot; the proxy set validates."""
        request = call.request
        training_rows = dataset_rows(call.artifacts, request["training"], Role.TRAINING)
        validation_rows = dataset_rows(call.artifacts, request["validation"], Role.PROXY)
        require_disjoint(training_rows, validation_rows)
        training = self._materialize(call, "training", Role.TRAINING)
        validation = self._materialize(call, "validation", Role.PROXY)
        epochs = self._requested_epochs(request)
        sets = self._generated_sets(request)
        manifest, synthetic = self._with_generated(call, sets, (training_rows, validation_rows), training,
                                                   training / binding.spec.data_format.manifest)
        candidate = self._train(call, binding, OperationIO(call.workspace, call.output, call.checkpoint, mining=training,
                                                         validation=validation, training=manifest, epochs=epochs))
        ids = sorted(training_rows[1])
        provenance = {**self.provenance(call, Coverage(request["training"], Role.TRAINING, len(ids))),
                      "validation": request["validation"], **self._generated_provenance(sets),
                      **({"epochs": epochs} if epochs is not None else {}),
                      **self._tuning(request)}
        return self._result(call, Trained(candidate, [*ids, *synthetic], provenance))

    @staticmethod
    def _generated_sets(request: Mapping[str, Any]) -> list[Mapping[str, Any]]:
        """The request's synthetic sets that made rows (a round that mined returns an empty one)."""
        return [result for result in request.get("generated") or () if result.get("count")]

    @staticmethod
    def _generated_provenance(sets: list[Mapping[str, Any]]) -> dict[str, Any]:
        """The provenance entry of the synthetic sets trained on (empty without any)."""
        if not sets:
            return {}
        return {"generated": [{"dataset": result["dataset"], "count": result["count"]} for result in sets]}

    def _with_generated(self, call: Invocation, sets: list[Mapping[str, Any]], held: tuple[Snapshot, Snapshot],
                        root: Path, manifest: Path) -> tuple[Path, list[str]]:
        """The training manifest with the synthetic ``sets`` added, and their sample ids: each set written into the
        workspace (``generated-<n>``), its files moved beside the training data's (``root``, whose images the native
        training reads: files, as the training data's are, since training refuses an image that resolves outside
        that folder) and its rows appended after ``manifest``'s in a new manifest. A file several rows of one set
        share (pas-sdg's three captioned rows of an image) is moved once. ``manifest`` itself and no ids without
        any set. Raises ValueError when a synthetic set shares a sample or an image with the training data or the
        validation set (``held``), or with another set, or would replace a file of ``root``.
        """
        if not sets:
            return manifest, []
        layout = get_format(self.binding.format)
        rows, synthetic, moved = read_jsonl(manifest), [], {}
        seen = {key for snapshot in held for key in snapshot[1]}
        for number, result in enumerate(sets):
            snapshot = dataset_rows(call.artifacts, result["dataset"], Role.TRAINING)
            for other in held:
                require_disjoint(snapshot, other)
            repeated = seen & set(snapshot[1])
            if repeated:
                raise ValueError(f"Synthetic samples repeat training or validation samples: {sorted(repeated)[:5]}")
            seen |= set(snapshot[1])
            folder = materialize_dataset(call.artifacts, result["dataset"], Placement(
                call.workspace / f"generated-{number}", DatasetKind(Role.TRAINING, self.binding.format)))
            for row in read_jsonl(folder / layout.manifest):
                for name in layout.assets(row):
                    if moved.get(name) == folder:
                        continue
                    target = root / name
                    if target.exists() or target.is_symlink():
                        raise ValueError(f"A synthetic file would replace the training data's {name}")
                    target.parent.mkdir(parents=True, exist_ok=True)
                    shutil.move(folder / name, target)
                    moved[name] = folder
                rows.append(row)
                synthetic.append(layout.identity(row)[0])
        combined = call.workspace / "training-with-generated.jsonl"
        combined.write_text("".join(json.dumps(row) + "\n" for row in rows))
        return combined, synthetic

    def _tuned(self, request: Mapping[str, Any]) -> PackBinding:
        """The binding a trial's ``hyperparameters`` derive: ``self.binding`` with the flat dot-path values
        merged into its config (validated; the manifest needs a ``config_schema``). ``self.binding``
        unchanged when the request carries none; the fingerprint always stays the base binding's.
        """
        values = request.get("hyperparameters")
        if values is None:
            return self.binding
        manifest = self.binding.spec.manifest
        if not manifest.get("config_schema"):
            raise ValueError("hyperparameters need the manifest's config_schema")
        check_overrides(values, manifest["config_schema"])
        return replace(
            self.binding,
            config=pack_config(manifest, merge(self.binding.config, as_config(values))),
        )

    @staticmethod
    def _tuning(request: Mapping[str, Any]) -> dict[str, Any]:
        """The provenance entry of a request's trial ``hyperparameters`` (empty when it carries none)."""
        return {"hyperparameters": request["hyperparameters"]} if request.get("hyperparameters") else {}

    def _requested_epochs(self, request: Mapping[str, Any]) -> int | None:
        """The request's per-experiment epochs; raises when the bound model cannot honor them."""
        epochs = request.get("epochs")
        if epochs is not None and not self.binding.spec.supports_epochs:
            raise ValueError(f"Model {self.binding.model} does not support per-experiment epochs")
        return epochs

    def _train(self, call: Invocation, binding: PackBinding, io: OperationIO) -> Path:
        """Run native training; return the nonempty checkpoint it produced."""
        self.run_native(binding, io)
        candidate = binding.spec.trained_checkpoint(binding, call.output)
        if not candidate.is_file() or not candidate.stat().st_size:
            raise ValueError("Training produced no checkpoint")
        return candidate

    def _result(self, call: Invocation, trained: Trained) -> dict[str, Any]:
        """The training result: the checkpoint stored as an object, the trained sample ids, the provenance and the
        trainer's own files it kept (``KEPT_FILES``, each stored as an object by its file name when it wrote one)."""
        kept = {name.value: call.artifacts.put_file(call.output / name.value, schema)
                for name, schema in KEPT_FILES if (call.output / name.value).is_file()}
        return {"schema_version": SCHEMA_VERSION, "checkpoint": call.artifacts.put_file(trained.checkpoint, ArtifactSchema.CHECKPOINT),
                "trained_sample_ids": list(trained.sample_ids), "provenance": trained.provenance, "artifacts": kept}


class ExportOp(ModelOperation):
    """Export a checkpoint (quantized or not) as ONNX graphs with ``export.json``; every exported file is stored."""

    operation, kind = Operation.EXPORT, ComponentKind.EXPORTER

    def execute(self, call: Invocation) -> dict[str, Any]:
        """Export the checkpoint: ``export.json`` and every file it lists stored as objects, and the provenance."""
        binding = self.binding
        self.run_native(binding, OperationIO(call.workspace, call.output, call.checkpoint, resolved=call.context.resolved))
        metadata = binding.spec.export_metadata(call.output)
        document = json.loads(metadata.read_text())
        files = [call.artifacts.put_file(metadata.parent / entry["path"], schema)
                 for entry, schema in _exported_files(document)]
        return {"schema_version": SCHEMA_VERSION,
                "metadata": call.artifacts.put_file(metadata, ArtifactSchema.EXPORT_METADATA), "files": files,
                "provenance": self.run_provenance(call)}


def _exported_files(document: Mapping[str, Any]) -> list[tuple[Mapping[str, Any], ArtifactSchema]]:
    """Every file ``export.json`` lists with its artifact schema: graphs, their external data, then sidecars."""
    files = []
    for graph in document["graphs"]:
        files.append((graph["file"], ArtifactSchema.ONNX_MODEL))
        files += [(entry, ArtifactSchema.ONNX_DATA) for entry in graph["external_data"]]
    return files + [(entry, ArtifactSchema.EXPORT_SIDECAR) for entry in document["sidecars"]]


OPERATION_COMPONENTS = {Operation.PREDICT: PredictOp, Operation.EVALUATE: EvaluateOp, Operation.TRAIN: TrainOp,
                        Operation.EXPORT: ExportOp}
