# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""The model configurations in this gear and the ``ConfigSpec`` naming them.

They are not published: khai reads only its built-in configuration (siglip2-pas, which moved there),
so khai's global catalog does not list these models. ``CONFIG`` is what this repository's
suites declare with ``khai.core.cv.config.installed`` (``tests/conftest.py``). The FoundationPose
worker pack also includes its composed manifest for running with an explicit pack path."""

from khai.core.cv.config.spec import ConfigSpec

CONFIG = ConfigSpec(name="pytorch", models="khai_pytorch.config.models")

__all__ = ["CONFIG"]
