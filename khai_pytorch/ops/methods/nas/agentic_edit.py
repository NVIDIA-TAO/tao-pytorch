# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Search method agentic: apply an Astra-proposed typed architecture edit, validated before any training (experimental).

Skeleton: registered, not built yet. The host refuses it unless ``search_space.experimental`` is true.
"""
from collections.abc import Mapping
from typing import Any

from khai.core.cv.vocab import ErrorCode, Hook, Method
from khai.core.errors import CapabilityError
from khai.op.registry import register
from khai_pytorch.ops.methods.nas.base import NasMethod


@register(Method.AGENTIC_EDIT)
class AgenticEdit(NasMethod):
    """Search method agentic: apply an Astra-proposed typed architecture edit, validated before any training (experimental)."""

    requires = (Hook.PARAMS,)
    experimental = True

    def run(self, request: Mapping[str, Any], context: Any) -> dict[str, Any]:
        """Not built yet: raises ``CapabilityError`` (``not_implemented``)."""
        raise CapabilityError(ErrorCode.NOT_IMPLEMENTED.value, "nas.agentic_edit is designed, not built yet")
