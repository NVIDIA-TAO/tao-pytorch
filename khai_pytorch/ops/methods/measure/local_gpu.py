# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Time the model on the worker's device: the container GPU, or the CPU when the bound configuration runs there.

The bound pack (the request's ``model``, ``pack`` and ``config``) loads the request's ``checkpoint`` and predicts
samples of its ``dataset``: ``warmup_runs`` untimed predictions, then ``timed_runs`` timed ones (wall clock around
each; CUDA work is synchronised before each reading). It reports ``latency_ms`` (the mean per prediction) and, on CUDA,
``peak_memory_mb``. The deployment target's latency is estimated from this device (``target.estimated``) unless the
target names this device and requires no explicit engine precision. Only observed measurements may satisfy guards.
"""
import sys
import time
from collections.abc import Mapping
from typing import Any, ClassVar

from khai.core.cv.api import kpi as M
from khai.core.cv.api import SYSTEM_TASK
from khai.op.api import MeasureMethod
from khai.op.api import register

from khai_pytorch.ops.methods.measure import params
from khai_pytorch.ops.methods.packs import DatasetRequest, Samples, open_pack, samples

MS_PER_S = 1000
BYTES_PER_MB = 1024 * 1024
DEVICE_OPTION = "device"                     # the pack configuration key naming where the model runs


def _cuda() -> Any:
    """``torch.cuda`` when the pack imported torch and a GPU is present, else None (no import here: CPU packs stay
    torch-free).
    """
    torch = sys.modules.get("torch")
    return torch.cuda if torch is not None and torch.cuda.is_available() else None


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


@register("local_gpu")
class LocalGpu(MeasureMethod):
    """Time the model on the container GPU (edge latency marked estimated)."""

    params_model = params.LocalGpu
    defaults: ClassVar[dict] = {"warmup_runs": 10, "timed_runs": 100}

    def run(self, request: Mapping[str, Any], context: Any) -> dict[str, Any]:
        """Time the request's checkpoint on this device: ``latency_ms`` (and ``peak_memory_mb`` on CUDA), the target and
        whether the KPI's ``system`` guards hold. Runs only inside a Job.
        """
        if context is None:
            raise ValueError("measure.local_gpu runs inside a Job: it reads the checkpoint and the samples there")
        pack = open_pack(request)
        pack.load(context.artifacts.path(request["checkpoint"]))
        dataset = DatasetRequest(request["dataset"], request["dataset_role"], "samples")
        timed_samples = samples(context, dataset, pack.manifest["data_format"])
        cuda = _cuda()
        if cuda is not None:
            cuda.reset_peak_memory_stats()
        seconds = _timed(pack, timed_samples, self.params)
        measured = {"latency_ms": MS_PER_S * sum(seconds) / len(seconds)}
        if cuda is not None:
            measured["peak_memory_mb"] = cuda.max_memory_allocated() / BYTES_PER_MB
        device = str(pack.config.get(DEVICE_OPTION, ""))
        guards = [guard for guard in request.get("guards", ()) if guard.get("task") == SYSTEM_TASK]
        deployment = request["deployment"]
        estimated = deployment["device"] != device or deployment.get("precision") is not None
        return {"schema_version": 1, "holds": not estimated and M.guards_hold({SYSTEM_TASK: measured}, guards),
                "measured": measured,
                "checkpoint": request["checkpoint"], "method": self.name,
                "target": {"device": request["deployment"]["device"], "measured_on": device,
                           "estimated": estimated, "runs": len(seconds)}}
