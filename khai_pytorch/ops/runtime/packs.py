# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Pack adapter: one manifest-driven ``ModelSpec`` for every khai.op model.

The pack's manifest supplies identity, operations, defaults and a configuration schema; the task adapter (per task
profile, not per model) supplies the data format, metric, analyzer and result reading. Adding a model therefore
needs no host code.
"""
import json
from collections.abc import Mapping
from copy import deepcopy
from pathlib import Path
from typing import Any

from khai.core.cv.api import CONTRACT_VERSION, RESULT_FILE, PackResult
from khai.core.cv.api import IMAGES_DIR
from khai.core.cv.api import ArtifactSchema, ErrorCode
from khai.core.cv.api import ValidationError
from khai.op.api import tasks
from khai.op.api import ScoringContext
from khai.op.api import Snapshot
from khai.op.api import load_manifest

from khai_pytorch.ops.names import REQUIRED_PACK_OPERATIONS, StackOperation
from khai_pytorch.ops.runtime.binding import (
    ModelSpec,
    NativeRun,
    OperationIO,
    PackBinding,
    ScoredData,
)
from khai_pytorch.ops.runtime.tasks import task_adapter


def _data_paths(directory: Path, manifest: str) -> dict[str, str]:
    """A job's ``{manifest, images}`` for a materialized dataset directory."""
    return {"manifest": str(directory / manifest), "images": str(directory / IMAGES_DIR)}


class PackModelSpec(ModelSpec):
    """The ``ModelSpec`` of one khai.op pack: its manifest and its task's adapter."""

    def __init__(self, pack: str | Path) -> None:
        """Load and check the pack's manifest: its task has code in ``khai.op.tasks`` (else ``ValidationError``
        ``unsupported_task``), its data format is the task's and it declares every required operation (else ValueError).
        """
        self.pack_dir = Path(pack).resolve()
        manifest = load_manifest(self.pack_dir)
        if manifest["tasks"][0] not in tasks.TASKS:
            raise ValidationError(ErrorCode.UNSUPPORTED_TASK.value, f"No task {manifest['task_profile']} in khai.op.tasks")
        task = task_adapter(manifest["tasks"][0])
        if manifest["data_format"] != task.data_format.name:
            raise ValueError(f"Pack data format {manifest['data_format']} differs from task format {task.data_format.name}")
        missing = set(REQUIRED_PACK_OPERATIONS) - set(manifest["operations"])
        if missing:
            raise ValueError(f"Pack {manifest['id']} must implement {', '.join(sorted(missing))}")
        # Packs without "train" (e.g. frozen encoders) join evaluation workflows but cannot be DEFT-trained; packs
        # without "export" cannot leave the model gear as ONNX.
        self.operations = tuple(manifest["operations"])
        self.manifest, self.task = manifest, task
        self.id, self.title = manifest["id"], manifest["title"]
        self.task_profile, self.data_format = task.profile, task.data_format
        self.metric, self.metrics = deepcopy(task.metric), task.metrics
        self.failure_kinds = task.failure_kinds
        self.supports_epochs = bool(manifest.get("supports_epochs"))

    def job(self, operation: str, binding: PackBinding, io: OperationIO) -> dict[str, Any]:
        """The PackJob of one native operation on the bound pack; it carries the component Job's decision values and
        the plan's scoring options (``scoring.options``).
        """
        job = {"contract_version": CONTRACT_VERSION, "operation": operation, "model": self.id, "pack": str(binding.pack),
               "checkpoint": str(io.checkpoint), "config": binding.config, "output": str(io.output),
               **self._job_data(operation, io), **io.resolved.native(io.scoring)}
        if operation == StackOperation.MINE:   # the resolved mining params as the policy, and the pool ids to skip
            mining = {"policy": dict(io.resolved.method("mining").params), "exclude": list(io.exclude)}
            if io.report is not None:
                mining["gap_report"] = str(io.report)
            if io.seeds is not None:
                mining["seeds"] = list(io.seeds)
            if io.embeddings is not None:
                mining["proxy_embeddings"] = str(io.embeddings)
            job["options"] = {**job.get("options", {}), **mining}
        if io.options:  # the component request's own ``options`` (score/embed carry theirs verbatim)
            job["options"] = {**job.get("options", {}), **io.options}
        if io.overrides:  # the pack-slot overrides ``flows.run`` applies for this Job only
            job["options"] = {**job.get("options", {}), "overrides": dict(io.overrides)}
        return job

    def _job_data(self, operation: str, io: OperationIO) -> dict[str, Any]:
        """The job's data fields: none to export, ``training`` (+ ``validation``, ``epochs``) to train, else
        ``dataset``.
        """
        layout = self.data_format.manifest
        if operation == StackOperation.EXPORT:
            return {}
        if operation == StackOperation.SCORE:
            return {"dataset": _data_paths(io.dataset, layout), "pool": _data_paths(io.pool, layout)}
        if operation != StackOperation.TRAIN:
            return {"dataset": _data_paths(io.dataset, layout)}
        data = {"training": {"manifest": str(io.training), "images": str(io.mining / IMAGES_DIR)}}
        if io.validation is not None:
            data["validation"] = _data_paths(io.validation, layout)
        if io.epochs is not None:
            data["epochs"] = io.epochs
        return data

    def _result(self, operation: str, output: Path) -> dict[str, Any]:
        """The native run's validated ``result.json`` in ``output``; raises ValueError unless it answers ``operation``
        of this model.
        """
        result = PackResult.check(json.loads((output / RESULT_FILE).read_text()), "pack result")
        if (result["operation"], result["model"]) != (operation, self.id):
            raise ValueError("Pack result does not match the requested operation")
        return result

    def export_metadata(self, output: Path) -> Path:
        """The ``export.json`` the pack's ``export`` result names in ``output``."""
        return output / self._result(StackOperation.EXPORT, output)["export_metadata"]

    def trained_checkpoint(self, binding: PackBinding, output: Path) -> Path:
        """The checkpoint file the pack's ``train`` result names in ``output``."""
        return output / self._result(StackOperation.TRAIN, output)["checkpoint"]

    @staticmethod
    def scoring_context(binding: PackBinding, scored: ScoredData) -> ScoringContext:
        """How ``scored`` is scored: the plan's scoring options when given (fair comparison), else the binding's
        ``task_options``, with the Job's decision values.
        """
        options = scored.scoring if scored.scoring is not None else binding.config.get("task_options")
        return ScoringContext(options=options, resolved=scored.resolved)

    def collect(self, binding: PackBinding, run: NativeRun,
                scored: ScoredData) -> tuple[list[dict], dict, list, dict | None, dict | None]:
        """``(records, predictions_ref, assets, metrics, embeddings_ref)`` of a native predict / evaluate run (no
        assets); ``metrics`` is None for predict, and an evaluate run's reported metrics must agree with the task's own
        scoring. ``embeddings_ref``: the run's ``embeddings`` file (one unit vector per dataset row, in dataset order),
        None when it wrote none.
        """
        result = self._result(run.operation, run.output)
        records, predictions, measurements = self.task.read_measurements(run.output / result["measurements"], scored.data,
                                                                         scored.artifacts)
        metrics = None
        if run.operation == StackOperation.EVALUATE:
            metrics = self.task.checked_metrics(measurements, result["metrics"], self.scoring_context(binding, scored))
        embeddings = None
        if result.get("embeddings"):
            embeddings = scored.artifacts.put_file(run.output / result["embeddings"], ArtifactSchema.EMBEDDINGS)
        return records, predictions, [], metrics, embeddings

    def recompute_metrics(self, binding: PackBinding, scored: ScoredData, result: Mapping[str, Any]) -> dict[str, float]:
        """The task's metrics recomputed from the measurements saved as ``result``'s ``predictions``."""
        measurements = scored.artifacts.read_json(result["predictions"])
        return self.task.recompute_metrics(measurements, scored.data, self.scoring_context(binding, scored))

    def analysis_request(self, binding: PackBinding, data: Snapshot, records: list[dict]) -> tuple[dict, dict]:
        """No request fields from the binding (analysis options are the data gear's, not the model's)."""
        return {}, {}

    def delivery(self, binding: PackBinding, data: Snapshot) -> dict[str, Any]:
        """The task's delivery-manifest fields for ``data``."""
        return self.task.delivery(data)
