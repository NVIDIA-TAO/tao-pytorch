# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Time the model on the worker's device: the container GPU, or the CPU when the bound configuration runs there.

The bound pack (the request's ``model``, ``pack`` and ``config``) loads the request's ``checkpoint`` and predicts
samples of its ``dataset``: ``warmup_runs`` untimed predictions, then ``timed_runs`` timed ones (wall clock around
each; CUDA work is synchronised before each reading). It reports ``latency_ms`` (the mean per prediction) and, on CUDA,
``peak_memory_mb``. The deployment target's latency is estimated from this device (``target.estimated``) unless the
target is this device. ``holds``: every ``system`` guard of the KPI holds on the measurements.
"""
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
import sys
import time
from typing import Any

from khai.core.cv import kpi as M
from khai.core.cv.kpi import SYSTEM_TASK
from khai.core.cv.schema.packs import IMAGES_DIR
from khai.core.cv.vocab import Method
from khai.op.components.data import read_rows
from khai.op.datasets import DatasetKind, Placement, get_format, materialize_dataset
from khai.op.registry import register
from khai.op.jobs.jobs import pack_directory
from khai.op.loader import load_entry, load_manifest, pack_config
from khai.op.methods.measure import MeasureMethod

MS_PER_S = 1000
BYTES_PER_MB = 1024 * 1024
DEVICE_OPTION = "device"                     # the pack configuration key naming where the model runs


@dataclass(frozen=True)
class Samples:
    """What a timed prediction reads: dataset rows and their image directory."""

    rows: Sequence[Mapping[str, Any]]
    images: Path


def _cuda() -> Any:
    """``torch.cuda`` when the pack imported torch and a GPU is present, else None (no import here: CPU packs stay
    torch-free).
    """
    torch = sys.modules.get("torch")
    return torch.cuda if torch is not None and torch.cuda.is_available() else None


def _open_pack(request: Mapping[str, Any]) -> tuple[Any, Mapping[str, Any]]:
    """The request's bound pack, instantiated with its configuration (manifest defaults beneath the request's)."""
    directory = pack_directory(request)
    manifest = load_manifest(directory)
    if manifest["id"] != request["model"]:
        raise ValueError(f"Request model {request['model']} differs from pack {manifest['id']}")
    config = pack_config(manifest, request.get("config") or {})
    return load_entry(directory, manifest)(manifest, directory, config), config


def _samples(request: Mapping[str, Any], context: Any, data_format: str) -> Samples:
    """The request's dataset written into the Job's workspace, read as rows."""
    kind = DatasetKind(request["dataset_role"], data_format)
    directory = materialize_dataset(context.artifacts, request["dataset"], Placement(context.workspace / "samples", kind))
    return Samples(read_rows(directory / get_format(data_format).manifest), directory / IMAGES_DIR)


def _timed(pack: Any, samples: Samples, params: Mapping[str, Any]) -> list[float]:
    """Seconds per timed prediction, after the warmup ones (rows cycle when there are fewer than the runs)."""
    warmup, cuda, seconds = params["warmup_runs"], _cuda(), []
    for index in range(warmup + params["timed_runs"]):
        started = time.perf_counter()
        pack.predict(samples.rows[index % len(samples.rows)], samples.images)
        if cuda is not None:
            cuda.synchronize()
        if index >= warmup:
            seconds.append(time.perf_counter() - started)
    return seconds


@register(Method.LOCAL_GPU)
class LocalGpu(MeasureMethod):
    """Time the model on the container GPU (edge latency marked estimated)."""

    def run(self, request: Mapping[str, Any], context: Any) -> dict[str, Any]:
        """Time the request's checkpoint on this device: ``latency_ms`` (and ``peak_memory_mb`` on CUDA), the target and
        whether the KPI's ``system`` guards hold. Runs only inside a Job.
        """
        if context is None:
            raise ValueError("measure.local_gpu runs inside a Job: it reads the checkpoint and the samples there")
        pack, config = _open_pack(request)
        pack.load(context.artifacts.path(request["checkpoint"]))
        samples = _samples(request, context, pack.manifest["data_format"])
        cuda = _cuda()
        if cuda is not None:
            cuda.reset_peak_memory_stats()
        seconds = _timed(pack, samples, self.params)
        measured = {"latency_ms": MS_PER_S * sum(seconds) / len(seconds)}
        if cuda is not None:
            measured["peak_memory_mb"] = cuda.max_memory_allocated() / BYTES_PER_MB
        device = str(config.get(DEVICE_OPTION, ""))
        guards = [guard for guard in request.get("guards", ()) if guard.get("task") == SYSTEM_TASK]
        return {"schema_version": 1, "holds": M.guards_hold({SYSTEM_TASK: measured}, guards), "measured": measured,
                "checkpoint": request["checkpoint"], "method": self.name,
                "target": {"device": request["deployment"]["device"], "measured_on": device,
                           "estimated": request["deployment"]["device"] != device, "runs": len(seconds)}}
