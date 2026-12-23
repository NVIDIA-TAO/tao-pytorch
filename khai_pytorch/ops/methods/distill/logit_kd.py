# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Match the teacher's output distribution (temperature-scaled KL) plus the task loss.

Skeleton: registered, not built yet (``run`` raises ``not_implemented``); this module is its only home.
"""
from collections.abc import Mapping
from typing import Any, ClassVar

from khai.core.cv.api import ErrorCode, Hook
from khai.core.cv.api import CapabilityError
from khai.op.api import register

from khai_pytorch.ops.methods.distill import params
from khai_pytorch.ops.methods.distill.base import DistillMethod


@register("logit_kd")
class LogitKD(DistillMethod):
    """Match the teacher's output distribution (temperature-scaled KL) plus the task loss."""

    params_model = params.LogitKD
    defaults: ClassVar[dict] = {"temperature": 4.0, "kd_weight": 0.5}
    built = False

    requires = (Hook.KD_LOSS,)
    experimental = True

    def run(self, request: Mapping[str, Any], context: Any) -> dict[str, Any]:
        """Not built yet: raises ``CapabilityError`` (``not_implemented``)."""
        raise CapabilityError(ErrorCode.NOT_IMPLEMENTED.value, "distill.logit_kd is designed, not built yet")
