# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""The distill interface every distill method implements."""
from collections.abc import Mapping
from typing import Any

from khai.core.cv.vocab import Module
from khai.op.registry import Method


class DistillMethod(Method):
    """(teacher, student, data, mode short | full) → student checkpoint."""

    module = Module.DISTILL

    def run(self, request: Mapping[str, Any], context: Any) -> dict[str, Any]:
        """The student checkpoint for ``request``; every distill method implements it."""
        raise NotImplementedError
