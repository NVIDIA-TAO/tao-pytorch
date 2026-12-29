# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Fit ladder rung fp16: cast the model to FP16 (no calibration, no Q/DQ nodes); ``keep_fp32`` modules stay in FP32.

An export's ONNX graphs are cast the same way; ``keep_fp32`` then names nodes. The graphs keep the types of their inputs
and outputs, and INT8 layers (Q/DQ nodes) they already have.
"""
from typing import Any

from khai.core.cv.loading import load
from khai.core.cv.schema.export import ExportMetadata
from khai.core.cv.vocab import ErrorCode, Hook, Method, Precision, QuantizedPrecision
from khai.core.errors import ValidationError
from khai.op.registry import register
from khai_pytorch.ops.methods.quantize.base import QuantizeMethod, Quantizing
from khai_pytorch.ops.methods.quantize.graphs import ONNXRUNTIME, GraphPlan, GraphWork, runtime_version
from khai_pytorch.ops.quantization import cast_half

TOOL = "torch"


@register(Method.PTQ_FP16)
class PtqFp16(QuantizeMethod):
    """Fit ladder rung fp16: cast the model to FP16, ``keep_fp32`` modules left in FP32."""

    requires = (Hook.EXPORT,)
    precision = QuantizedPrecision.FP16

    def quantize(self, quantizing: Quantizing) -> dict[str, Any]:
        """Cast the loaded model to FP16 in place."""
        torch = load("torch")
        keep_fp32 = list(self.params["keep_fp32"])
        cast_half(quantizing.pack.model, keep_fp32)
        return {"tool": TOOL, "tool_version": torch.__version__, "explicit": False, "excluded": keep_fp32,
                "calibration": None}

    def check_export(self, metadata: ExportMetadata) -> None:
        """The export has layers in FP32 to cast."""
        done = metadata.quantization
        if done is not None and QuantizedPrecision.FP16 in (done.precision, done.other_precision):
            raise ValidationError(ErrorCode.INVALID_ARGUMENTS.value, "The export's graphs are in FP16 already")

    def graph_plan(self) -> GraphPlan:
        """Everything in FP16 but ``keep_fp32``."""
        keep_fp32 = list(self.params["keep_fp32"])
        return GraphPlan({"keep_fp32": keep_fp32}, Precision.FP16.value, {
            "precision": self.precision.value, "method": self.name, "tool": ONNXRUNTIME,
            "tool_version": runtime_version(), "explicit": False, "excluded": keep_fp32, "keep_fp32": keep_fp32}, keep_fp32)

    def quantize_graph(self, work: GraphWork) -> Any:
        """The graph as it is: the cast is all there is to do."""
        return load("onnx").load(str(work.source))
