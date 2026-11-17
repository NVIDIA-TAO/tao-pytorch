# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""The model gear's model configurations that have not moved to khai yet (dinov3, segformer,
oneformer, mask-grounding-dino, siglip2) and the ``ConfigSpec`` naming them.

They are not published: khai reads only its built-in configuration (siglip2-pas, which moved there),
so khai's catalog and the worker do not list these models. ``CONFIG`` is what this repository's
suites declare with ``khai.core.cv.config.installed`` (``tests/conftest.py``)."""

from khai.core.cv.config.spec import ConfigSpec

CONFIG = ConfigSpec(name="pytorch", models="khai_pytorch.config.models")

__all__ = ["CONFIG"]
