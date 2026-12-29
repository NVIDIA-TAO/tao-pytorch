# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""How far the outputs of a changed ONNX graph are from the original's, on input samples (ONNX Runtime)."""
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

from khai.core.cv.loading import load
from khai.core.cv.vocab import Device, ErrorCode
from khai.core.errors import CapabilityError

from khai_pytorch.ops.graph_exports import invalid

CUDA_PROVIDER, CPU_PROVIDER = "CUDAExecutionProvider", "CPUExecutionProvider"


def differences(before: Path, after: Path, name: str, samples: Sequence[Mapping[str, Path]], device: str
                ) -> list[dict[str, Any]]:
    """The ``OutputDifference`` of every output of graph ``name`` over ``samples`` (input name -> ``.npy`` file).
    ``invalid_arguments`` when a graph does not run, or an output has another shape or is finite in other places;
    ``not_available`` for a GPU ONNX Runtime cannot use.
    """
    numpy = load("numpy")
    sessions = [_session(path, f"graph {name} {when} the change", device) for path, when in
                ((before, "before"), (after, "after"))]
    names = [output.name for output in sessions[0].get_outputs()]
    largest, total, count, reference = ([0.0] * len(names) for _ in range(4))
    for sample in samples:
        feed = {tensor: numpy.load(path, allow_pickle=False) for tensor, path in sample.items()}
        runs = [_outputs(session, names, feed, f"graph {name} {when} the change") for session, when in
                zip(sessions, ("before", "after"), strict=True)]
        for index, (old, new) in enumerate(zip(*runs, strict=True)):
            old, new = (numpy.asarray(value, dtype=numpy.float64) for value in (old, new))
            if old.shape != new.shape:
                raise invalid(f"graph {name}: output {names[index]} is {list(new.shape)} after the change, "
                              f"{list(old.shape)} before")
            finite = numpy.isfinite(old)
            if not numpy.array_equal(finite, numpy.isfinite(new)):
                raise invalid(f"graph {name}: output {names[index]} has NaN or infinite values at other places after "
                              "the change")
            old, new = old[finite], new[finite]
            if not old.size:
                continue
            apart = numpy.abs(new - old)
            largest[index] = max(largest[index], float(apart.max()))
            total[index] += float(apart.sum())
            count[index] += apart.size
            reference[index] = max(reference[index], float(numpy.abs(old).max()))
    return [{"output": output, "max_abs": largest[index], "mean_abs": total[index] / (count[index] or 1),
             "reference_max_abs": reference[index]} for index, output in enumerate(names)]


def _session(path: Path, what: str, device: str) -> Any:
    """A session on ``device``, with graph optimizations off: they fuse the two graphs differently."""
    kind, _, index = device.partition(":")
    gpu = kind == Device.CUDA.value
    if gpu:
        load("torch")  # loads the CUDA libraries ONNX Runtime needs
    runtime = load("onnxruntime")
    options = runtime.SessionOptions()
    options.graph_optimization_level = runtime.GraphOptimizationLevel.ORT_DISABLE_ALL
    options.log_severity_level = 3  # errors
    providers = [(CUDA_PROVIDER, {"device_id": int(index or 0)})] if gpu else []
    if gpu and CUDA_PROVIDER not in runtime.get_available_providers():
        raise _no_gpu(device)
    try:
        session = runtime.InferenceSession(str(path), options, providers=[*providers, CPU_PROVIDER])
    except Exception as error:  # ONNX Runtime's exceptions share no base class
        raise invalid(f"{what} does not load in ONNX Runtime: {error}") from None
    if gpu and CUDA_PROVIDER not in session.get_providers():
        raise _no_gpu(device)
    return session


def _no_gpu(device: str) -> CapabilityError:
    return CapabilityError(ErrorCode.NOT_AVAILABLE.value, f"ONNX Runtime cannot run on {device} here (it needs "
                           "onnxruntime-gpu and a GPU); set the device to cpu")


def _outputs(session: Any, names: Sequence[str], feed: Mapping[str, Any], what: str) -> list[Any]:
    """The outputs ``names`` of one run."""
    try:
        return session.run(list(names), dict(feed))
    except Exception as error:  # ONNX Runtime's exceptions share no base class
        raise invalid(f"{what} does not run in ONNX Runtime: {error}") from None


__all__ = ["differences"]
