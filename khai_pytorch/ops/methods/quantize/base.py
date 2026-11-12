# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""The quantize interface every quantize method implements."""
from collections.abc import Mapping
from typing import Any

from khai.core.cv.vocab import Module
from khai.op.registry import Method


class QuantizeMethod(Method):
    """(checkpoint, calibration data, precision) → quantized checkpoint."""

    module = Module.QUANTIZE

    def run(self, request: Mapping[str, Any], context: Any) -> dict[str, Any]:
        """The quantized checkpoint for ``request``; every quantize method implements it."""
        raise NotImplementedError
