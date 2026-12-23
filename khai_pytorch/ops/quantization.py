# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Quantized checkpoints: a quantized model's weights, its quantizer state and how it was quantized, in one file.

A quantize method (``khai_pytorch.ops.methods.quantize``) changes the loaded model in place (ModelOpt fake quantization, or
a cast to FP16) and saves it here; ``ModelPack.load`` reads the file back, so ``evaluate`` scores the quantized model
and ``export`` writes its Q/DQ graphs with no step of their own.

The file is an uncompressed zip, told apart from other checkpoints by its member names (a Job's inputs have no
suffix):

- ``khai-quantized.json``: ``format``, ``dtype`` and ``quantization`` (the ``khai_pytorch.contracts.Quantized`` fields: precision,
  method, tool, excluded patterns, calibration ...), readable without torch;
- ``model.pt``: ``torch.save`` of ``{"state_dict", "modelopt_state"}`` (``modelopt_state`` is None for FP16).

Restoring needs the model's structure without its trained weights: ``ModelPack.build_architecture``. The quantizer
state is applied to it (ModelOpt), then every weight and quantizer buffer is loaded strictly.
"""
import io
import json
import zipfile
from collections.abc import Iterable, Mapping
from dataclasses import dataclass
from fnmatch import fnmatchcase
from pathlib import Path
from typing import Any

from khai.core.cv.api import load, optional_module

FORMAT = "khai.quantized-checkpoint.v1"
METADATA_MEMBER = "khai-quantized.json"
WEIGHTS_MEMBER = "model.pt"
FLOAT16, FLOAT32 = "float16", "float32"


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
        state, dtype and weights; FP16 modules kept in FP32 (``excluded``) get their casts back.
        """
        torch = load("torch")
        device = next(model.parameters()).device
        if self.modelopt_state is not None:
            mto = load("modelopt.torch.opt")
            model = mto.restore_from_modelopt_state(model, dict(self.modelopt_state))
        if self.dtype == FLOAT16:
            cast_half(model, self.quantization.get("excluded", ()))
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


def matches(name: str, patterns: Iterable[str]) -> bool:
    """Whether module ``name`` or one of its parents matches one of the ``fnmatch`` ``patterns``."""
    parts = name.split(".")
    prefixes = [".".join(parts[:end]) for end in range(1, len(parts) + 1)]
    return any(fnmatchcase(prefix, pattern) for pattern in patterns for prefix in prefixes)


def cast_half(model: Any, keep_fp32: Iterable[str] = ()) -> Any:
    """Cast ``model`` to FP16 in place, the modules matching ``keep_fp32`` (and their children) left in FP32: their
    inputs are cast to FP32 and their outputs back to FP16. Returns ``model``.
    """
    torch = load("torch")
    keep_fp32 = tuple(keep_fp32)
    model.half()
    kept = [module for name, module in model.named_modules()
            if name and matches(name, keep_fp32) and not matches(name.rpartition(".")[0], keep_fp32)]
    for module in kept:
        module.float()
        module.register_forward_pre_hook(lambda _, args: _cast(args, torch.float32))
        module.register_forward_hook(lambda _, __, output: _cast(output, torch.float16))
    return model


def _cast(value: Any, dtype: Any) -> Any:
    """``value`` with every floating-point tensor in it (tuples and lists too) cast to ``dtype``."""
    torch = load("torch")
    if isinstance(value, torch.Tensor):
        return value.to(dtype) if value.is_floating_point() else value
    if isinstance(value, (tuple, list)):
        return type(value)(_cast(item, dtype) for item in value)
    return value


__all__ = ["FORMAT", "QuantizedCheckpoint", "cast_half", "is_quantized", "matches", "read", "save"]
