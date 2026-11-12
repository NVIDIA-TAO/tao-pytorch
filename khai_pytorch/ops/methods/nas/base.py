# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""The nas interface every nas method implements."""
from collections.abc import Mapping
from typing import Any

from khai.core.cv.vocab import Module
from khai.op.registry import Method


class NasMethod(Method):
    """(base model, candidate spec from the NAS controller) → candidate student network."""

    module = Module.NAS

    def run(self, request: Mapping[str, Any], context: Any) -> dict[str, Any]:
        """The candidate student network for ``request``; every nas method implements it."""
        raise NotImplementedError
