# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Match the teacher's output distribution (temperature-scaled KL) plus the task loss.

Skeleton: registered, not built yet (``run`` raises ``not_implemented``); this module is its only home.
"""
from collections.abc import Mapping
from typing import Any

from khai.core.cv.vocab import ErrorCode, Hook, Method
from khai.core.errors import CapabilityError
from khai.op.registry import register
from khai_pytorch.ops.methods.distill.base import DistillMethod


@register(Method.LOGIT_KD)
class LogitKD(DistillMethod):
    """Match the teacher's output distribution (temperature-scaled KL) plus the task loss."""

    requires = (Hook.KD_LOSS,)

    def run(self, request: Mapping[str, Any], context: Any) -> dict[str, Any]:
        """Not built yet: raises ``CapabilityError`` (``not_implemented``)."""
        raise CapabilityError(ErrorCode.NOT_IMPLEMENTED.value, "distill.logit_kd is designed, not built yet")
