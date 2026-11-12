# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Post-training INT8 quantization, calibrated on the proxy role (ModelOpt).

Skeleton: registered, not built yet (``run`` raises ``not_implemented``); this module is its only home.
"""
from collections.abc import Mapping
from typing import Any

from khai.core.cv.vocab import ErrorCode, Hook, Method
from khai.core.errors import CapabilityError
from khai.op.registry import register
from khai_pytorch.ops.methods.quantize.base import QuantizeMethod


@register(Method.PTQ_INT8)
class PtqInt8(QuantizeMethod):
    """Post-training INT8 quantization, calibrated on the proxy role (ModelOpt)."""

    requires = (Hook.EXPORT,)

    def run(self, request: Mapping[str, Any], context: Any) -> dict[str, Any]:
        """Not built yet: raises ``CapabilityError`` (``not_implemented``)."""
        raise CapabilityError(ErrorCode.NOT_IMPLEMENTED.value, "quantize.ptq_int8 is designed, not built yet")
