# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""How a model family's operations run (``ModelSpec``), a model bound inside a Job (``PackBinding``) and the paths one
native operation gets (``OperationIO``).

``packs.PackModelSpec`` implements ``ModelSpec`` for every pack manifest. The host binds models from the
khai.core catalog (the host's model registry in khai.harness) and sends the binding with each Job; ``runtime.bind`` re-creates it
here, in the operation container, where the pack's code runs.
"""
from collections.abc import Mapping
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from khai.op.api import Snapshot
from khai.op.api import NO_VALUES, Resolved

__all__ = ["ModelSpec", "NativeRun", "OperationIO", "PackBinding", "ScoredData"]


@dataclass(frozen=True)
class NativeRun:
    """One finished native operation: what it was and the directory it wrote."""

    operation: str
    output: Path


@dataclass(frozen=True)
class ScoredData:
    """A dataset an evaluation scored: the artifact store, the verified snapshot, the plan's scoring options
    (``None``: the binding's own) and the Job's decision values (tolerance, COCO protocol).
    """

    artifacts: Any
    data: Snapshot
    scoring: Mapping[str, Any] | None = None
    resolved: Resolved = NO_VALUES


@dataclass(frozen=True)
class OperationIO:
    """Paths prepared by a core component for one native model operation: the materialized ``dataset``, or for
    training the ``training`` manifest, the ``mining`` directory its images are in and the ``validation`` set.
    """

    workspace: Path
    output: Path
    checkpoint: Path
    dataset: Path | None = None
    mining: Path | None = None
    validation: Path | None = None
    training: Path | None = None
    pool: Path | None = None  # Score: the materialized candidate pool (``dataset`` holds the query rows).
    options: dict | None = None  # Score/embed: the component request's own ``options``, carried into the native Job.
    epochs: int | None = None  # Per-experiment training length; None keeps the binding default.
    exclude: tuple[str, ...] = ()  # Mining: the pool sample ids already acquired (``mining`` is the pool directory).
    report: Path | None = None  # Mining: the round's gap report (the analyze step's), so the proxy is not analyzed again.
    seeds: tuple[str, ...] | None = None  # Mining: the proxy samples routed to mining; None: the report's failing ones.
    embeddings: Path | None = None  # Mining: the proxy's embeddings (the analyzed evaluation's), so they are not re-encoded.
    scoring: dict | None = None  # The plan's scoring options for the task (same for every candidate); None: binding default.
    resolved: Resolved = NO_VALUES  # The component Job's decision values; the native Job carries them on.
    overrides: dict | None = None  # Train: approved pack-slot overrides for this Job only.
    inputs: Path | None = None  # the Job's staged inputs (``flows.run`` resolves a slot's bundle there).


@dataclass(frozen=True)
class PackBinding:
    """A model bound inside a Job: the pack directory, its resolved configuration, the host binding's identity
    (``fingerprint``: the digest the host registered the operation under, recorded in every provenance) and the
    pack's ``ModelSpec`` (``spec``).
    """

    model: str
    pack: Path
    config: dict
    fingerprint: str
    spec: Any = field(compare=False, repr=False)

    @property
    def profile(self) -> str:
        """The bound model's task profile."""
        return self.spec.task_profile

    @property
    def format(self) -> str:
        """The name of the bound model's data format."""
        return self.spec.data_format.name


class ModelSpec:
    """Model-family knowledge for the operation container.

    ``metric`` is the primary metric (``id``, ``direction``, ``unit``, ``bounds``, ``protocol``); ``metrics`` lists
    every metric id. ``failure_kinds`` is the task's gap-analysis vocabulary. ``binding``
    arguments are ``PackBinding`` instances and ``artifacts`` the Job's artifact store (``jobs.JobArtifacts``).
    """

    id = ""
    title = ""
    operations = ()  # the model operations it implements: its manifest's (``PackModelSpec``)
    supports_epochs = False  # True when job() honors OperationIO.epochs
    task_profile = ""
    data_format = None
    metric = {}
    metrics = ()
    failure_kinds = ()

    def job(self, operation: str, binding: PackBinding, io: OperationIO) -> dict[str, Any]:
        """The PackJob of one native operation (``flows.run`` runs it in this process)."""
        raise NotImplementedError

    def trained_checkpoint(self, binding: PackBinding, output: Path) -> Path:
        """Locate the single checkpoint file produced by native training."""
        raise NotImplementedError

    def collect(self, binding: PackBinding, run: NativeRun,
                scored: ScoredData) -> tuple[list[dict], dict, list, dict | None, dict | None]:
        """Read native predict/evaluate outputs.

        Returns ``(records, predictions_ref, assets, metrics, embeddings_ref)``; ``metrics`` is
        None for predict, ``embeddings_ref`` None when the run wrote no embeddings. Records are
        analyzer inputs joined to ground truth.
        """
        raise NotImplementedError

    def recompute_metrics(self, binding: PackBinding, scored: ScoredData, result: Mapping[str, Any]) -> dict[str, float]:
        """Recompute evaluation metrics from saved prediction evidence."""
        raise NotImplementedError

    def analysis_request(self, binding: PackBinding, data: Snapshot, records: list[dict]) -> tuple[dict, dict]:
        """``(fields, context)``: extra analyzer request fields (options) and context (e.g. label maps)."""
        return {}, {}

    def delivery(self, binding: PackBinding, data: Snapshot) -> dict[str, Any]:
        """Model-specific fields for a delivery manifest (e.g. label map, preprocessing)."""
        return {}
