# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Search method weight_sharing: a pruned or supernet subnet built from the teacher's own weights (experimental).

Skeleton: registered, not built yet. The host refuses it unless ``search_space.experimental`` is true.
"""
from collections.abc import Mapping
from typing import Any, ClassVar

from khai.core.cv.api import ErrorCode, Hook
from khai.core.cv.api import CapabilityError
from khai.op.api import register

from khai_pytorch.ops.methods.nas import params
from khai_pytorch.ops.methods.nas.base import NasMethod


@register("weight_sharing")
class WeightSharing(NasMethod):
    """Search method weight_sharing: a pruned or supernet subnet built from the teacher's own weights (experimental)."""

    params_model = params.WeightSharing
    defaults: ClassVar[dict] = {}
    built = False

    requires = (Hook.PARAMS,)
    experimental = True

    def run(self, request: Mapping[str, Any], context: Any) -> dict[str, Any]:
        """Not built yet: raises ``CapabilityError`` (``not_implemented``)."""
        raise CapabilityError(ErrorCode.NOT_IMPLEMENTED.value, "nas.weight_sharing is designed, not built yet")
