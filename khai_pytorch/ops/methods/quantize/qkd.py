# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Fit ladder rung qkd: quantization-aware distillation from the FP teacher.

Skeleton: registered, not built yet (``run`` raises ``not_implemented``); this module is its only home.
"""
from collections.abc import Mapping
from typing import Any, ClassVar

from khai.core.cv.api import ErrorCode, Hook, QuantizedPrecision
from khai.core.cv.api import CapabilityError
from khai.op.api import register

from khai_pytorch.ops.methods.quantize import params
from khai_pytorch.ops.methods.quantize.base import QuantizeMethod


@register("qkd")
class Qkd(QuantizeMethod):
    """Fit ladder rung qkd: quantization-aware distillation from the FP teacher."""

    params_model = params.Qkd
    defaults: ClassVar[dict] = {}
    built = False

    requires = (Hook.EXPORT, Hook.KD_LOSS,)
    precision = QuantizedPrecision.INT8
    experimental = True

    def run(self, request: Mapping[str, Any], context: Any) -> dict[str, Any]:
        """Not built yet: raises ``CapabilityError`` (``not_implemented``)."""
        raise CapabilityError(ErrorCode.NOT_IMPLEMENTED.value, "quantize.qkd is designed, not built yet")
