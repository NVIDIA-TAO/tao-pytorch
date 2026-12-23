# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Fit ladder rung mixed_precision: INT8 (``ptq_int8``) with named layers left in floating point.

``keep_fp16`` names the layers (``fnmatch`` module patterns, e.g. the ``next_fit_action`` answer); they join the
unquantized modules. Finding the ``sensitive_layers`` most sensitive layers on its own is not built yet: without
``keep_fp16`` the Job fails with ``not_implemented``.
"""

from typing import ClassVar

from khai.core.cv.api import ErrorCode
from khai.core.cv.api import CapabilityError
from khai.op.api import register

from khai_pytorch.ops.methods.quantize import params
from khai_pytorch.ops.methods.quantize.base import Quantizing
from khai_pytorch.ops.methods.quantize.ptq_int8 import PtqInt8


@register("mixed_precision")
class MixedPrecision(PtqInt8):
    """Fit ladder rung mixed_precision: INT8 with the ``keep_fp16`` layers left in floating point."""

    params_model = params.MixedPrecision
    defaults: ClassVar[dict] = {"calibration_samples": 512, "algorithm": "max", "exclude": [], "per_channel_weights": True, "keep_fp16": [], "sensitive_layers": 4}

    def excluded(self, quantizing: Quantizing) -> list[str]:
        """The INT8 exclusions plus ``keep_fp16``; ``CapabilityError`` (``not_implemented``) without it."""
        if not self.params["keep_fp16"]:
            raise CapabilityError(ErrorCode.NOT_IMPLEMENTED.value,
                                  "quantize.mixed_precision cannot find sensitive layers yet; give keep_fp16")
        return [*super().excluded(quantizing), *self.params["keep_fp16"]]
