# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Quantized checkpoints: a quantized model's weights, its quantizer state and how it was quantized, in one file.

A quantize method (``khai_pytorch.ops.methods.quantize``) changes the loaded model in place (ModelOpt fake quantization,
or a cast to FP16) and saves it here; ``ModelPack.load`` reads the file back, so ``evaluate`` scores the quantized model
and ``export`` writes its Q/DQ graphs with no step of their own.

The file is an uncompressed zip, told apart from other checkpoints by its member names (a Job's inputs have no
suffix):

- ``khai-quantized.json``: ``format``, ``dtype`` and ``quantization`` (the ``components.Quantized`` fields: precision,
  method, tool, the precision of each layer, calibration ...), readable without torch;
- ``model.pt``: ``torch.save`` of ``{"state_dict", "modelopt_state"}`` (``modelopt_state`` is None for FP16).

Restoring needs the model's structure without its trained weights: ``ModelPack.build_architecture``. The quantizer
state is applied to it (ModelOpt), then every weight and quantizer buffer is loaded strictly.
"""
import io
import json
import sys
import zipfile
from collections.abc import Iterator, Mapping
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from khai.core.cv.loading import load, optional_module
from khai.core.cv.vocab import Precision

from khai_pytorch.ops.layer_precisions import LayerPrecisions
from khai_pytorch.ops.onnx_graphs import FP8_PEAK

FORMAT = "khai.quantized-checkpoint.v1"
METADATA_MEMBER = "khai-quantized.json"
WEIGHTS_MEMBER = "model.pt"
FLOAT16, FLOAT32 = "float16", "float32"
DTYPES = {Precision.FP16: FLOAT16, Precision.FP32: FLOAT32}


@dataclass(frozen=True)
class QuantizedCheckpoint:
    """A read quantized checkpoint: its weights and quantizer state, the dtype it was saved in and its
    ``quantization`` record.
    """

    state_dict: Mapping[str, Any]
    modelopt_state: Mapping[str, Any] | None
    dtype: str
    quantization: Mapping[str, Any]

    def restore(self, model: Any) -> Any:
        """``model`` (the bare architecture, ``ModelPack.build_architecture``) with this checkpoint's quantizer
        state, dtype and weights; the modules of an FP16 one that run in FP32 get their casts back.
        """
        torch = load("torch")
        device = next(model.parameters()).device
        if self.modelopt_state is not None:
            mto = load("modelopt.torch.opt")
            model = mto.restore_from_modelopt_state(model, dict(self.modelopt_state))
            _saturate_fp8()
        if self.dtype == FLOAT16:
            cast_layers(model, LayerPrecisions.recorded(self.quantization))
        else:
            model.to(getattr(torch, self.dtype))
        model.load_state_dict(dict(self.state_dict), strict=True)
        return model.to(device).eval()


def is_quantized(path: str | Path) -> bool:
    """Whether ``path`` holds a quantized checkpoint (by its zip members; no weights are read)."""
    if not zipfile.is_zipfile(path):
        return False
    with zipfile.ZipFile(path) as archive:
        return METADATA_MEMBER in archive.namelist()


def read(path: str | Path) -> QuantizedCheckpoint:
    """The quantized checkpoint at ``path``; ValueError when it is not one or has another format."""
    torch = load("torch")
    if not is_quantized(path):
        raise ValueError(f"{path} is not a quantized checkpoint")
    with zipfile.ZipFile(path) as archive:
        metadata = json.loads(archive.read(METADATA_MEMBER))
        if metadata.get("format") != FORMAT:
            raise ValueError(f"Unsupported quantized checkpoint format {metadata.get('format')!r}; supported: {FORMAT}")
        with archive.open(WEIGHTS_MEMBER) as stream:
            weights = torch.load(stream, map_location="cpu", weights_only=True)  # a stored member: seekable
    return QuantizedCheckpoint(weights["state_dict"], weights["modelopt_state"], metadata["dtype"],
                               metadata["quantization"])


def save(model: Any, path: str | Path, quantization: Mapping[str, Any]) -> Path:
    """Write ``model`` (quantized in place) to ``path`` with its ``quantization`` record; return ``path``."""
    torch = load("torch")
    state = {"state_dict": model.state_dict(), "modelopt_state": _modelopt_state(model)}
    buffer = io.BytesIO()
    torch.save(state, buffer)
    dtype = FLOAT16 if any(parameter.dtype == torch.float16 for parameter in model.parameters()) else FLOAT32
    metadata = {"format": FORMAT, "dtype": dtype, "quantization": dict(quantization)}
    path = Path(path)
    with zipfile.ZipFile(path, "w", compression=zipfile.ZIP_STORED, allowZip64=True) as archive:
        archive.writestr(METADATA_MEMBER, json.dumps(metadata, sort_keys=True, allow_nan=False))
        archive.writestr(WEIGHTS_MEMBER, buffer.getvalue())
    return path


def _modelopt_state(model: Any) -> dict[str, Any] | None:
    """The model's ModelOpt state, or None when ModelOpt never changed it (an FP16 cast)."""
    mto = optional_module("modelopt.torch.opt")
    if mto is None:
        return None
    return mto.modelopt_state(model) if mto.ModeloptStateManager.is_converted(model) else None


def cast_layers(model: Any, precisions: LayerPrecisions) -> Any:
    """Cast ``model`` to its precisions (FP16 and FP32) in place. Where a module's differs from its parent's, its inputs
    are cast to its own and its outputs back. Returns ``model``.
    """
    torch = load("torch")
    dtypes = {precision: getattr(torch, name) for precision, name in DTYPES.items()}
    chosen = {"": precisions.default}
    model.to(dtypes[precisions.default])
    for name, module in list(model.named_modules())[1:]:   # parents first
        outer, own = chosen[name.rpartition(".")[0]], precisions.of_module(name)
        chosen[name] = own
        if own != outer:
            module.to(dtypes[own])
            module.register_forward_pre_hook(
                lambda _, args, kwargs, dtype=dtypes[own]: (
                    _cast(args, dtype), {key: _cast(value, dtype) for key, value in kwargs.items()}), with_kwargs=True)
            module.register_forward_hook(lambda _, __, output, dtype=dtypes[outer]: _cast(output, dtype))
    return model


def _saturate_fp8() -> None:
    """Make ModelOpt's FP8 quantizers saturate at their range, as QuantizeLinear and TensorRT do: 0.41's turn a larger
    value (an input unlike the calibration samples) into NaN.
    """
    load("modelopt.torch.quantization.tensor_quant:scaled_e4m3_impl")
    module = sys.modules["modelopt.torch.quantization.tensor_quant"]
    original = module.scaled_e4m3_impl
    if getattr(original, "saturates", False):
        return

    def saturating(inputs: Any, amax: Any = None) -> Any:
        """ModelOpt's FP8 fake quantization of ``inputs`` limited to ``amax``."""
        if amax is not None:
            limit = amax.to(inputs.dtype)
            inputs = inputs.clamp(-limit, limit)
        return original(inputs, amax)

    saturating.saturates = True
    module.scaled_e4m3_impl = saturating


@contextmanager
def standard_fp8_nodes() -> Iterator[None]:
    """Trace FP8 quantizers as standard QuantizeLinear / DequantizeLinear nodes (opset 19 on). ModelOpt 0.41 traces
    operators of its own, whose unknown shapes fail the export of a convolution.
    """
    load("modelopt.torch.quantization.export_onnx:export_fp8")
    module = sys.modules["modelopt.torch.quantization.export_onnx"]
    original, module.export_fp8 = module.export_fp8, _export_fp8
    try:
        yield
    finally:
        module.export_fp8 = original


def _export_fp8(graph: Any, inputs: Any, amax: Any, _: Any) -> Any:
    """The Q/DQ nodes of one FP8 quantizer whose range is ``amax``."""
    torch = load("torch")
    scale = graph.op("Constant", value_t=torch.tensor(1.0 if amax is None else float(amax) / FP8_PEAK))
    zero = graph.op("Constant", value_t=torch.zeros((), dtype=torch.float8_e4m3fn))
    return graph.op("DequantizeLinear", graph.op("QuantizeLinear", inputs, scale, zero), scale, zero)


def _cast(value: Any, dtype: Any) -> Any:
    """``value`` with every floating-point tensor in it (tuples and lists too) cast to ``dtype``."""
    torch = load("torch")
    if isinstance(value, torch.Tensor):
        return value.to(dtype) if value.is_floating_point() else value
    if isinstance(value, (tuple, list)):
        return type(value)(_cast(item, dtype) for item in value)
    return value


__all__ = ["FORMAT", "QuantizedCheckpoint", "cast_layers", "is_quantized", "read", "save", "standard_fp8_nodes"]
