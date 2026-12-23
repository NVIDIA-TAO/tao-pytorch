# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""The model stack's Job components: ``PredictOp``, ``InferOp``, ``EvaluateOp``, ``TrainOp`` and ``ExportOp`` (one
model binding's native run), built on the runtime's ``ModelOperation``. ``OPERATION_COMPONENTS`` maps each operation
to its class.
"""

import json
from collections.abc import Iterable, Mapping
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Any

from khai.core.cv.api import (
    ArtifactSchema,
    ComponentKind,
    ErrorCode,
    OutputFile,
    Precision,
    Role,
    ValidationError,
    as_config,
    check_overrides,
    task_digest,
)
from khai.op.api import (
    SCHEMA_VERSION,
    Coverage,
    EmbeddingFiles,
    Invocation,
    ScoreFiles,
    Snapshot,
    applied_overrides,
    dataset_rows,
    installed_digest,
    merge,
    pack_config,
    read_jsonl,
    require_disjoint,
)

from khai_pytorch.ops.names import StackOperation
from khai_pytorch.ops.runtime.binding import (
    NativeRun,
    OperationIO,
    PackBinding,
    ScoredData,
)
from khai_pytorch.ops.runtime.operations import ModelOperation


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
                                             resolved=resolved, inputs=call.artifacts.inputs))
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
    request = {"schema_version": SCHEMA_VERSION, "task_profile": binding.profile, **options, "context": context}
    if call.request.get("round"):  # the DEFT round the analyzed evaluation belongs to
        request["iteration"] = call.request["round"]
    return request


class PredictOp(_ScoringOperation):
    """Predict on the proxy snapshot and emit the model analyzer's request."""

    operation, kind = StackOperation.PREDICT, ComponentKind.INFERENCER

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


class InferOp(_ScoringOperation):
    """Infer on the request's snapshot: the serialized predictions the pseudo-labelling reads, in
    ``predict``'s result shape (the inferencer's shared request/result contract)."""

    operation, kind = StackOperation.INFER, ComponentKind.INFERENCER

    def execute(self, call: Invocation) -> dict[str, Any]:
        """Predict on the snapshot in its own role (``predict`` is the proxy's; ``infer`` serves any
        role, e.g. an unlabeled pool for pseudo-labels): the predictions file the native ``infer``
        flow wrote, the analyzer's request and the provenance."""
        request = call.request
        data = dataset_rows(call.artifacts, request["dataset"])
        role = data[0]["role"]
        dataset = self._materialize(call, "dataset", role)
        self.run_native(
            self.binding,
            OperationIO(call.workspace, call.output, call.checkpoint, dataset=dataset,
                        scoring=request.get("scoring"), resolved=call.context.resolved, inputs=call.artifacts.inputs),
        )
        result = self.binding.spec._result(self.operation, call.output)
        records, predictions, _ = self.binding.spec.task.read_predictions(
            call.output / result["predictions"], data, call.artifacts
        )
        analysis = analysis_request(self.binding, call, data, records, predictions)
        analysis["context"]["dataset_role"] = role
        return {"schema_version": SCHEMA_VERSION, "analysis_request": {**analysis, "records": records},
                "predictions": predictions, "assets": [],
                "provenance": self.provenance(call, Coverage(request["dataset"], role, len(data[1])))}


class EmbedOp(ModelOperation):
    """Embed the request's snapshot in the model's own space (``khai/embeddings@1``): the matrix, the
    row sample ids and the metadata file a model-free ``mine`` joins under
    ``options.embeddings.{queries,pool}.{vectors,sample_ids}``.
    """

    operation, kind = StackOperation.EMBED, ComponentKind.INFERENCER

    def execute(self, call: Invocation) -> dict[str, Any]:
        """Run the native ``embed`` flow on the request's snapshot and answer its files by reference."""
        request = call.request
        data = dataset_rows(call.artifacts, request["dataset"])
        dataset = self._materialize(call, "dataset", data[0]["role"])
        self.run_native(
            self.binding,
            OperationIO(call.workspace, call.output, call.checkpoint, dataset=dataset,
                        options=request.get("options"), resolved=call.context.resolved,
                        inputs=call.artifacts.inputs),
        )
        result = self.binding.spec._result(self.operation, call.output)
        files = EmbeddingFiles.inside(call.output)
        artifacts = call.artifacts
        return {"schema_version": SCHEMA_VERSION,
                "embeddings": artifacts.put_file(files.vectors, ArtifactSchema.EMBEDDINGS),
                "sample_ids": artifacts.put_file(files.sample_ids, ArtifactSchema.JSON),
                "embeddings_metadata": artifacts.put_file(files.metadata, ArtifactSchema.JSON),
                "embedding_space": result["embedding_space"], "count": result["count"]}


class EvaluateOp(_ScoringOperation):
    """Measure a checkpoint on a validation or benchmark snapshot."""

    operation, kind = StackOperation.EVALUATE, ComponentKind.EVALUATOR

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
        # the scoring provenance the host's KPI values compare: the installed scorer bundle's
        # digest (the same builder describe publishes) and the task contract's
        provenance["scorer"] = installed_digest()
        provenance["task_contract"] = task_digest(self.binding.spec.task.task.profile)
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
    snapshot (the ``train`` workflow).
    """

    operation, kind = StackOperation.TRAIN, ComponentKind.TRAINER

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
        selected = request["selection"]
        if selected["pool"] != request["pool"] or selected["count"] < 1:
            raise ValueError("Training requires a nonempty selection from the declared pool")
        training = artifacts.path(selected["training_manifest"])
        ids = selected["sample_ids"]
        if len(ids) != len(set(ids)) or len(ids) != selected["count"] or read_jsonl(training) != [pool[1].get(key) for key in ids]:
            raise ValueError("Training selection must contain exact unchanged pool annotations")
        mining = self._materialize(call, "pool", Role.MINING_POOL)
        validation = self._materialize(call, "validation", Role.PROXY)
        epochs = self._requested_epochs(request)
        candidate = self._train(call, binding, OperationIO(call.workspace, call.output, call.checkpoint, mining=mining,
                                                         validation=validation, training=training, epochs=epochs,
                                                         overrides=request.get("overrides"), inputs=call.artifacts.inputs))
        provenance = {**self.provenance(call, Coverage(request["pool"], Role.MINING_POOL, len(ids))),
                      "validation": request["validation"], "training_manifest": selected["training_manifest"],
                      **({"epochs": epochs} if epochs is not None else {}),
                      **self._tuning(request), **self._ad_hoc(request)}
        return self._result(call, Trained(candidate, ids, provenance))

    def _train_on_snapshot(self, call: Invocation, binding: PackBinding) -> dict[str, Any]:
        """The ``train`` workflow: fine-tune on a whole ``training`` snapshot; the proxy set validates."""
        request = call.request
        training_rows = dataset_rows(call.artifacts, request["training"], Role.TRAINING)
        validation_rows = dataset_rows(call.artifacts, request["validation"], Role.PROXY)
        require_disjoint(training_rows, validation_rows)
        training = self._materialize(call, "training", Role.TRAINING)
        validation = self._materialize(call, "validation", Role.PROXY)
        epochs = self._requested_epochs(request)
        manifest = training / binding.spec.data_format.manifest
        candidate = self._train(call, binding, OperationIO(call.workspace, call.output, call.checkpoint, mining=training,
                                                         validation=validation, training=manifest, epochs=epochs,
                                                         overrides=request.get("overrides"), inputs=call.artifacts.inputs))
        ids = sorted(training_rows[1])
        provenance = {**self.provenance(call, Coverage(request["training"], Role.TRAINING, len(ids))),
                      "validation": request["validation"], **({"epochs": epochs} if epochs is not None else {}),
                      **self._tuning(request), **self._ad_hoc(request)}
        return self._result(call, Trained(candidate, ids, provenance))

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

    @staticmethod
    def _ad_hoc(request: Mapping[str, Any]) -> dict[str, Any]:
        """The provenance entry marking the approved code bundles a request's ``overrides`` ran
        (``ad_hoc_code``: their digests; empty when it carries none)."""
        overrides = request.get("overrides")
        if not overrides:
            return {}
        applied = applied_overrides(overrides)
        return {"ad_hoc_code": sorted({spec["bundle"] for spec in applied.values()})}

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

    operation, kind = StackOperation.EXPORT, ComponentKind.EXPORTER

    def execute(self, call: Invocation) -> dict[str, Any]:
        """Export the checkpoint: ``export.json`` and every file it lists stored as objects, and the provenance.
        A requested ``precision`` must be the export's own; ``invalid_settings`` when it is not.
        """
        binding = self.binding
        self.run_native(binding, OperationIO(call.workspace, call.output, call.checkpoint,
                                             resolved=call.context.resolved, inputs=call.artifacts.inputs))
        metadata = binding.spec.export_metadata(call.output)
        document = json.loads(metadata.read_text())
        wanted = call.request.get("precision")
        exported = (document.get("quantization") or {}).get("precision") or Precision.FP32.value
        if wanted is not None and wanted != exported:
            raise ValidationError(ErrorCode.INVALID_SETTINGS.value,
                                  f"The checkpoint exports at {exported}, not the requested {wanted}")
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


class ScoreOp(ModelOperation):
    """Hybrid mining's model half (``khai/mining-score-request@1``): the pool's scores against the
    failing proxy rows ``options.query_sample_ids`` names, answered as the scores document and its
    two embedding matrices by reference for a model-free ``select``.
    """

    operation, kind = StackOperation.SCORE, ComponentKind.ENHANCER

    def execute(self, call: Invocation) -> dict[str, Any]:
        """Run the native ``score`` flow on the request's ``dataset`` (the proxy the queries come from)
        and ``pool`` and answer the ``khai.op.mining`` files it wrote by reference."""
        request = call.request
        dataset = self._materialize(call, "dataset", dataset_rows(call.artifacts, request["dataset"])[0]["role"])
        pool = self._materialize(call, "pool", dataset_rows(call.artifacts, request["pool"])[0]["role"])
        self.run_native(
            self.binding,
            OperationIO(call.workspace, call.output, call.checkpoint, dataset=dataset, pool=pool,
                        options=request.get("options"), resolved=call.context.resolved,
                        inputs=call.artifacts.inputs),
        )
        files = ScoreFiles.inside(call.output)
        artifacts = call.artifacts
        return {"schema_version": SCHEMA_VERSION,
                "scores": {"document": artifacts.put_file(files.document, ArtifactSchema.MINING_SCORES),
                           "candidates": artifacts.put_file(files.candidates, ArtifactSchema.MINING_EMBEDDINGS),
                           "queries": artifacts.put_file(files.queries, ArtifactSchema.MINING_EMBEDDINGS)}}


OPERATION_COMPONENTS = {StackOperation.PREDICT: PredictOp, StackOperation.INFER: InferOp,
                        StackOperation.EMBED: EmbedOp, StackOperation.EVALUATE: EvaluateOp,
                        StackOperation.TRAIN: TrainOp, StackOperation.EXPORT: ExportOp, StackOperation.SCORE: ScoreOp}
