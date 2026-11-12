# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Fit ladder rung mixed_precision: INT8 with the sensitive layers kept in FP16 (the layers come from the decision point).

Skeleton: registered, not built yet (``run`` raises ``not_implemented``); this module is its only home.
"""
from collections.abc import Mapping
from typing import Any

from khai.core.cv.vocab import ErrorCode, Hook, Method
from khai.core.errors import CapabilityError
from khai.op.registry import register
from khai_pytorch.ops.methods.quantize.base import QuantizeMethod


@register(Method.MIXED_PRECISION)
class MixedPrecision(QuantizeMethod):
    """Fit ladder rung mixed_precision: INT8 with the sensitive layers kept in FP16 (the layers come from the decision point)."""

    requires = (Hook.EXPORT,)

    def run(self, request: Mapping[str, Any], context: Any) -> dict[str, Any]:
        """Not built yet: raises ``CapabilityError`` (``not_implemented``)."""
        raise CapabilityError(ErrorCode.NOT_IMPLEMENTED.value, "quantize.mixed_precision is designed, not built yet")
