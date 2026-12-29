# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""INT8 or FP8 Q/DQ nodes in an ONNX graph with ModelOpt, calibrated on samples of its input tensors.

ModelOpt 0.41 does several things without saying so, which this module does itself or checks:

* its calibration reader feeds the last sample at every step (the steps share one dict): ``SampleReader`` replaces it,
  and it loads one sample at a time;
* it calibrates on the CPU when it does not find cuDNN on ``LD_LIBRARY_PATH``: ``providers`` finds it, and fails when
  the GPU asked for would not be used;
* node names are regular expressions that match a prefix: it gets exact names;
* it writes over the file it reads, which may be a link to the user's own: it gets a copy;
* it opens TensorRT to look for plugin nodes, which fails without a GPU: ``quantize`` refuses those itself;
* it leaves out nodes it was asked to quantize (convolutions TensorRT has no 8-bit kernel for, transposed ones in FP8):
  ``quantize`` fails when a node was asked for by its name, and logs those a pattern matches;
* its FP8 scales are the INT8 ones times 448/127, so that a calibrated peak lands at 36 of FP8's 448; its PyTorch
  quantizers use peak / 448. ``_fp8_scales`` sets that too: an export and a checkpoint are quantized the same way, and the
  ranges reported are the calibrated ones (the accuracy of Fast-FoundationStereo did not tell the two apart);
* its FP16 cast takes minutes: it always writes FP32 here, and ``onnx_graphs.cast_fp16`` casts.
"""
import logging
import os
import re
import shutil
import sys
import tempfile
from collections.abc import Callable, Iterator, Mapping, Sequence
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from khai.core.cv.loading import load
from khai.core.cv.vocab import CalibrationAlgorithm, Device, ErrorCode, QuantizedPrecision
from khai.core.errors import CapabilityError, KhaiError, ValidationError

from khai_pytorch.ops import onnx_graphs
from khai_pytorch.ops.layer_precisions import LayerPrecisions

LOGGER = logging.getLogger(__name__)
ALGORITHMS = (CalibrationAlgorithm.MAX, CalibrationAlgorithm.ENTROPY)   # ModelOpt takes any other for max
WEIGHTED = ("Conv", "ConvTranspose", "Gemm", "MatMul")   # what a pattern of ``layers`` quantizes among its matches
TAKES = {QuantizedPrecision.INT8: "one with fewer than 16 channels only when TensorRT has an INT8 kernel for it",
         QuantizedPrecision.FP8: "only one with 16 or more input and output channels, not a transposed one"}
CUDA_PROVIDER = "CUDAExecutionProvider"
CUDNN = "libcudnn"
MAPPED_LIBRARIES = Path("/proc/self/maps")
LIBRARY_PATH = "LD_LIBRARY_PATH"


class SampleReader:
    """The calibration samples ModelOpt reads, loaded one at a time: ``samples`` is a list of input name -> ``.npy``
    file. ``read`` counts the samples served.
    """

    def __init__(self, samples: Sequence[Mapping[str, Path]]) -> None:
        self.samples, self.read = samples, 0

    def get_next(self) -> dict[str, Any] | None:
        """The next sample's tensors, or None after the last one."""
        if self.read == len(self.samples):
            return None
        self.read += 1
        return self._load(self.samples[self.read - 1])

    def get_first(self) -> dict[str, Any]:
        """The first sample's tensors, for a trial run."""
        return self._load(self.samples[0])

    def rewind(self) -> None:
        """Start again from the first sample."""
        self.read = 0

    def __iter__(self) -> Iterator[dict[str, Any]]:
        return self

    def __next__(self) -> dict[str, Any]:
        sample = self.get_next()
        if sample is None:
            raise StopIteration
        return sample

    @staticmethod
    def _load(sample: Mapping[str, Path]) -> dict[str, Any]:
        numpy = load("numpy")
        return {name: numpy.load(path, allow_pickle=False) for name, path in sample.items()}


@dataclass(frozen=True)
class Options:
    """How to quantize a graph: the ``precisions`` of its nodes, the calibration ``algorithm`` and ``device``."""

    precisions: LayerPrecisions
    algorithm: str
    device: str


def asked(model: Any, precisions: LayerPrecisions) -> list[str]:
    """The nodes of ``model`` that ``layers`` gives the quantized precision, of the types ModelOpt quantizes."""
    return [node.name for node in model.graph.node
            if node.op_type in WEIGHTED and precisions.of_node(node.name) == precisions.lowest]


def quantize(source: Path, target: Path, samples: Sequence[Mapping[str, Path]], options: Options) -> Any:
    """Write ``source`` with INT8 or FP8 Q/DQ nodes to ``target`` (the other layers in FP32) and return the model.

    ``invalid_arguments`` when nothing ModelOpt quantizes is left; ``not_available`` when the calibration would not run
    on ``options.device``.
    """
    onnx, precisions = load("onnx"), options.precisions
    model = onnx.load(str(source), load_external_data=False)
    plugins = onnx_graphs.plugin_nodes(model)
    if plugins:
        names = ", ".join(node.name for node in plugins)
        raise ValidationError(ErrorCode.INVALID_ARGUMENTS.value,
                              f"The graph has plugin nodes ONNX Runtime cannot calibrate ({names}): "
                              "quantize it before the plugins are put in")
    included = asked(model, precisions) if precisions.selective else []
    excluded = [] if included else [node.name for node in model.graph.node
                                    if node.name and precisions.of_node(node.name) != precisions.lowest]
    external = {entry.value for tensor in model.graph.initializer for entry in tensor.external_data
                if tensor.data_location == onnx.TensorProto.EXTERNAL and entry.key == "location"}
    reader = SampleReader(samples)
    modelopt_quantize = load("modelopt.onnx.quantization:quantize")
    target.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=target.parent) as folder, _patched_modelopt():
        copy = Path(folder) / source.name
        for name in (source.name, *external):
            (copy.parent / name).parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(source.parent / name, copy.parent / name)
        modelopt_quantize(
            str(copy), quantize_mode=precisions.lowest.value, calibration_data=reader,
            calibration_method=str(options.algorithm), calibration_eps=providers(options.device),
            nodes_to_quantize=_exactly(included), nodes_to_exclude=_exactly(excluded),
            use_external_data_format=bool(external), output_path=str(target), high_precision_dtype="fp32",
            log_level="WARNING",
            # it leaves out matrix-vector products; ``layers`` names them on purpose
            enable_gemv_detection_for_trt=not included)
    quantized = onnx.load(str(target))
    done = set(onnx_graphs.quantized_names(quantized))
    left = [name for name in included if name not in done]
    named = [name for name in left if name in precisions.patterns]
    if named or not done:
        what = ", ".join(named) or f"any node of {source.name}"
        raise ValidationError(ErrorCode.INVALID_ARGUMENTS.value,
                              f"ModelOpt does not quantize {what} to {precisions.lowest}: it takes a convolution with "
                              f"constant weights, and {TAKES[precisions.lowest]}")
    if left:
        LOGGER.warning("ModelOpt leaves %d nodes the layers patterns match in floating point: %s", len(left),
                       ", ".join(left))
    if reader.read != len(samples):
        raise KhaiError(ErrorCode.OP_FAILED.value,
                        f"The calibration read {reader.read} of the {len(samples)} samples")
    return quantized


def _exactly(names: Sequence[str]) -> list[str]:
    """Regular expressions that match these names only."""
    return [re.escape(name) + r"\Z" for name in names]


@contextmanager
def _patched_modelopt() -> Iterator[None]:
    """ModelOpt reads the calibration data it is given as it is (a ``SampleReader``) and does not open TensorRT."""
    load("modelopt.onnx.quantization:quantize")
    module = sys.modules["modelopt.onnx.quantization.quantize"]   # the package names its function the same
    tensorrt = load("modelopt.onnx.trt_utils")
    load("modelopt.onnx.quantization.fp8:int8_to_fp8")
    fp8 = sys.modules["modelopt.onnx.quantization.fp8"]
    provider, available, to_fp8 = module.CalibrationDataProvider, tensorrt.TRT_PYTHON_AVAILABLE, fp8.int8_to_fp8
    module.CalibrationDataProvider = lambda path, data, shapes=None: data
    tensorrt.TRT_PYTHON_AVAILABLE = False
    fp8.int8_to_fp8 = lambda model: _fp8_scales(model, to_fp8)
    try:
        yield
    finally:
        module.CalibrationDataProvider, tensorrt.TRT_PYTHON_AVAILABLE = provider, available
        fp8.int8_to_fp8 = to_fp8


def _fp8_scales(model: Any, to_fp8: Callable[[Any], Any]) -> Any:
    """``model`` (INT8) changed by ModelOpt's ``to_fp8``, with the scales that keep each tensor's calibrated peak."""
    numpy_helper = load("onnx.numpy_helper")

    def scales(graph: Any) -> dict[str, Any]:
        """The scale tensors of the Q/DQ nodes by name, where ``graph`` keeps them."""
        names = {node.input[1] for node in graph.node if node.op_type in onnx_graphs.QDQ}
        constants = {node.output[0]: node.attribute[0].t for node in graph.node if node.op_type == onnx_graphs.CONSTANT}
        constants.update({tensor.name: tensor for tensor in graph.initializer})
        return {name: tensor for name, tensor in constants.items() if name in names}

    int8 = {name: numpy_helper.to_array(tensor).copy() for name, tensor in scales(model.graph).items()}
    model = to_fp8(model)
    for name, tensor in scales(model.graph).items():
        values = (int8[name] * onnx_graphs.INT8_PEAK / onnx_graphs.FP8_PEAK).astype(int8[name].dtype)
        tensor.CopyFrom(numpy_helper.from_array(values, tensor.name))
    return model


# --- Device --------------------------------------------------------------------------------------------------------


def providers(device: str) -> list[str]:
    """ModelOpt's execution providers for ``device`` (``cpu``, ``cuda``, ``cuda:1``). ``not_available`` when ONNX
    Runtime cannot run on the GPU asked for.
    """
    kind, _, index = str(device).partition(":")
    if kind != Device.CUDA.value:
        return [Device.CPU.value]
    provider = f"{kind}:{index or 0}"
    _expose_cudnn()
    enabled = load("modelopt.onnx.quantization.ort_utils:_prepare_ep_list")([provider])
    if not enabled or not _runs(enabled):
        raise CapabilityError(ErrorCode.NOT_AVAILABLE.value,
                              f"ONNX Runtime cannot calibrate on {provider} here (it needs onnxruntime-gpu, a GPU and "
                              "cuDNN); set the device to cpu to calibrate there")
    return [provider, Device.CPU.value]


def _runs(enabled: Sequence[Any]) -> bool:
    """Whether a session given these providers really has the CUDA one (ONNX Runtime falls back to the CPU)."""
    onnx, runtime = load("onnx"), load("onnxruntime")
    helper, kind = onnx.helper, onnx.TensorProto.FLOAT
    tensors = [helper.make_tensor_value_info(name, kind, [1]) for name in ("x", "y")]
    graph = helper.make_graph([helper.make_node("Relu", ["x"], ["y"])], "probe", tensors[:1], tensors[1:])
    model = helper.make_model(graph, opset_imports=[helper.make_opsetid("", 17)], ir_version=8)
    session = runtime.InferenceSession(model.SerializeToString(), providers=list(enabled))
    return CUDA_PROVIDER in session.get_providers()


def _expose_cudnn() -> None:
    """Put the folder of the cuDNN PyTorch loaded on ``LD_LIBRARY_PATH``, where ModelOpt looks for it."""
    load("torch")   # loads cuDNN; ONNX Runtime then uses the same one
    if not MAPPED_LIBRARIES.is_file():
        return
    paths = {Path(line.split()[-1]) for line in MAPPED_LIBRARIES.read_text().splitlines() if CUDNN in line}
    known = [entry for entry in os.environ.get(LIBRARY_PATH, "").split(os.pathsep) if entry]
    folders = sorted({str(folder) for path in paths for folder in (path.parent, path.resolve().parent)} - set(known))
    if folders:
        os.environ[LIBRARY_PATH] = os.pathsep.join([*known, *folders])


__all__ = ["ALGORITHMS", "WEIGHTED", "Options", "SampleReader", "asked", "providers", "quantize"]
