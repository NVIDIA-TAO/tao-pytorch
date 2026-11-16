# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Fit ladder rung qkd: quantization-aware distillation from the FP teacher.

Skeleton: registered, not built yet (``run`` raises ``not_implemented``); this module is its only home.
"""
from collections.abc import Mapping
from typing import Any

from khai.core.cv.vocab import ErrorCode, Hook, Method, QuantizedPrecision
from khai.core.errors import CapabilityError
from khai.op.registry import register
from khai_pytorch.ops.methods.quantize.base import QuantizeMethod


@register(Method.QKD)
class Qkd(QuantizeMethod):
    """Fit ladder rung qkd: quantization-aware distillation from the FP teacher."""

    requires = (Hook.EXPORT, Hook.KD_LOSS,)
    precision = QuantizedPrecision.INT8

    def run(self, request: Mapping[str, Any], context: Any) -> dict[str, Any]:
        """Not built yet: raises ``CapabilityError`` (``not_implemented``)."""
        raise CapabilityError(ErrorCode.NOT_IMPLEMENTED.value, "quantize.qkd is designed, not built yet")
