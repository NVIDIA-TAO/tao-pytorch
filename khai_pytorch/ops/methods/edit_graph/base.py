# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""The edit_graph interface every edit_graph method implements."""
from collections.abc import Mapping
from typing import Any

from khai.core.cv.vocab import Module
from khai.op.registry import Method


class EditGraphMethod(Method):
    """(export, script) → the export with its ONNX graphs changed."""

    module = Module.EDIT_GRAPH

    def run(self, request: Mapping[str, Any], context: Any) -> dict[str, Any]:
        """The ``GraphEdited`` of ``request``; every edit_graph method implements it."""
        raise NotImplementedError
