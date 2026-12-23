# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Search method catalog: load a pretrained catalog model or a smaller member of the teacher's family as a candidate.

Skeleton: registered, not implemented yet. The NAS controller (khai.harness:
``khai.harness.cv.runner.decisions.model_gear.nas``) names the candidates; this method materializes one.
"""
from collections.abc import Mapping
from typing import Any, ClassVar

from khai.core.cv.api import ErrorCode
from khai.core.cv.api import CapabilityError
from khai.op.api import register

from khai_pytorch.ops.methods.nas import params
from khai_pytorch.ops.methods.nas.base import NasMethod


@register("catalog_variant")
class CatalogVariant(NasMethod):
    """Search method catalog: load a pretrained catalog model or a smaller member of the teacher's family as a candidate."""

    params_model = params.CatalogVariant
    defaults: ClassVar[dict] = {}
    built = False

    def run(self, request: Mapping[str, Any], context: Any) -> dict[str, Any]:
        """Not built yet: raises ``CapabilityError`` (``not_implemented``)."""
        raise CapabilityError(ErrorCode.NOT_IMPLEMENTED.value, "nas.catalog_variant is designed, not built yet")
