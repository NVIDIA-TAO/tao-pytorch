# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Fit ladder rung mixed_precision: INT8 (``ptq_int8``) with named layers left in floating point.

``keep_fp16`` names the layers (``fnmatch`` patterns of modules, or of an export's ONNX nodes, e.g. the
``next_fit_action`` answer); they join the unquantized ones, which run at ``other_precision`` (FP16 by default).
Finding the ``sensitive_layers`` most sensitive layers on its own is not built yet: without ``keep_fp16`` the Job fails
with ``not_implemented``.
"""

from khai.core.cv.vocab import ErrorCode, Method
from khai.core.errors import CapabilityError
from khai.op.registry import register
from khai_pytorch.ops.methods.quantize.ptq_int8 import PtqInt8


@register(Method.MIXED_PRECISION)
class MixedPrecision(PtqInt8):
    """Fit ladder rung mixed_precision: INT8 with the ``keep_fp16`` layers left in floating point."""

    def kept(self) -> dict[str, list[str]]:
        """The INT8 exclusions plus ``keep_fp16``; ``CapabilityError`` (``not_implemented``) without it."""
        if not self.params["keep_fp16"]:
            raise CapabilityError(ErrorCode.NOT_IMPLEMENTED.value,
                                  "quantize.mixed_precision cannot find sensitive layers yet; give keep_fp16")
        return {**super().kept(), "keep_fp16": list(self.params["keep_fp16"])}
