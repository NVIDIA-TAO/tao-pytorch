# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Search method weight_sharing: a pruned or supernet subnet built from the teacher's own weights (experimental).

Skeleton: registered, not built yet. The host refuses it unless ``search_space.experimental`` is true.
"""
from collections.abc import Mapping
from typing import Any

from khai.core.cv.vocab import ErrorCode, Hook, Method
from khai.core.errors import CapabilityError
from khai.op.registry import register
from khai_pytorch.ops.methods.nas.base import NasMethod


@register(Method.WEIGHT_SHARING)
class WeightSharing(NasMethod):
    """Search method weight_sharing: a pruned or supernet subnet built from the teacher's own weights (experimental)."""

    requires = (Hook.PARAMS,)
    experimental = True

    def run(self, request: Mapping[str, Any], context: Any) -> dict[str, Any]:
        """Not built yet: raises ``CapabilityError`` (``not_implemented``)."""
        raise CapabilityError(ErrorCode.NOT_IMPLEMENTED.value, "nas.weight_sharing is designed, not built yet")
