# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Post-training quantization at a precision per layer: ``precision`` for the model, ``layers`` for exceptions by name.

FP32 and FP16 layers are cast. INT8 and FP8 layers get ModelOpt quantizers calibrated on samples, which ``export``
writes as QuantizeLinear / DequantizeLinear nodes (explicit quantization) for an engine builder; the others then run in
FP16 or FP32 beside them.

* A checkpoint (``torch_qdq``): the patterns name modules. Calibration runs the pack's own prediction
  (``ModelPack.predict``) over the calibration dataset. Modules matching the pack's ``quantize_exclude`` get no
  quantizer, nor do modules the calibration never runs (e.g. ``nn.MultiheadAttention``'s ``out_proj``, whose weight the
  attention function reads directly): both are reported in ``excluded``. The layers without quantizers are cast to FP16
  in the exported graph; ``evaluate`` still runs them in FP32.
* An export (``graphs``, ``onnx_qdq``): the patterns name ONNX nodes. Calibration runs its graphs on samples of their
  input tensors. This also takes a mix a checkpoint cannot hold: INT8 or FP8, FP16 and FP32 layers together.

Finding the sensitive layers of a model is not built: ``layers`` names them.
"""
from collections.abc import Mapping
from typing import Any

from khai.core.cv.loading import load
from khai.core.cv.vocab import Hook, Method, QuantizedPrecision
from khai.op.registry import register

from khai_pytorch.ops.graph_exports import invalid
from khai_pytorch.ops.layer_precisions import LayerPrecisions, matches
from khai_pytorch.ops.methods.quantize import torch_qdq
from khai_pytorch.ops.methods.quantize.base import QuantizeMethod, Quantizing
from khai_pytorch.ops.methods.quantize.calibration import TOOL, algorithm_options, picked
from khai_pytorch.ops.methods.quantize.graphs import quantize_export
from khai_pytorch.ops.quantization import cast_layers

CAST_TOOL = "torch"


@register(Method.PTQ)
class Ptq(QuantizeMethod):
    """Post-training quantization at a precision per layer (FP32, FP16, INT8 or FP8)."""

    requires = (Hook.EXPORT,)

    @property
    def precisions(self) -> LayerPrecisions:
        """The precision of each layer."""
        return LayerPrecisions.of(self.params["precision"], self.params["layers"])

    def quantize_export(self, request: Mapping[str, Any], context: Any) -> dict[str, Any]:
        """The ``Quantized`` result of quantizing the request's export."""
        return quantize_export(self.name, self.precisions, self.params, request, context)

    def quantize(self, quantizing: Quantizing) -> dict[str, Any]:
        """Quantize or cast the loaded model in place."""
        precisions, model = self.precisions, quantizing.pack.model
        names = [name for name, _ in model.named_modules() if name]
        unmatched = [repr(pattern) for pattern in precisions.patterns
                     if not any(matches(name, [pattern]) for name in names)]
        if unmatched:
            raise invalid(f"No module of the model matches {', '.join(unmatched)} (layers)")
        if precisions.calibrated:
            return self._calibrated(quantizing, precisions)
        if quantizing.calibration is not None:
            raise invalid("FP16 is not calibrated: give calibration data only with INT8 or FP8 layers")
        cast_layers(model, precisions)
        return {"tool": CAST_TOOL, "tool_version": load("torch").__version__, "explicit": False, **precisions.record,
                "excluded": [], "calibration": None}

    def _calibrated(self, quantizing: Quantizing, precisions: LayerPrecisions) -> dict[str, Any]:
        """Put quantizers into the loaded model, calibrated on the calibration rows."""
        pack, params, calibration = quantizing.pack, self.params, quantizing.calibration
        if calibration is None:
            raise invalid(f"{precisions.lowest} needs calibration data (calibration, calibration_role)")
        if len(precisions.floating) > 1:
            raise invalid(f"The layers of an {precisions.lowest} checkpoint without quantizers all run in "
                          f"{precisions.rest}: export the floating-point checkpoint and quantize the export to have "
                          "FP16 and FP32 layers too")
        rows = picked(calibration.rows, params["calibration_samples"], params.get("seed"))
        if not rows:
            raise invalid("The calibration dataset has no rows")

        def forward_loop(_: Any) -> None:
            for row in rows:
                pack.predict(row, calibration.images)

        excluded = list(pack.quantize_exclude)
        excluded += torch_qdq.quantize(pack.model, precisions, excluded, params, forward_loop)
        if not torch_qdq.enabled(pack.model):
            raise invalid(f"No {precisions.lowest} layer is left: ModelOpt quantizes none of the modules asked for "
                          f"(left out: {', '.join(excluded) or 'none'})")
        return {"tool": TOOL, "tool_version": load("modelopt").__version__, "explicit": True, **precisions.record,
                "per_channel_weights": params["per_channel_weights"] and precisions.lowest == QuantizedPrecision.INT8,
                "excluded": excluded, "calibration": {"samples": len(rows), **algorithm_options(params)}}
