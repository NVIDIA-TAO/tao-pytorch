# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Fit ladder rung fp16: cast the model to FP16 (no calibration, no Q/DQ nodes); ``keep_fp32`` modules stay in FP32."""
from typing import Any

from khai.core.cv.loading import load
from khai.core.cv.vocab import Hook, Method, QuantizedPrecision
from khai.op.registry import register
from khai_pytorch.ops.methods.quantize.base import QuantizeMethod, Quantizing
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
