# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""The model gear's model configurations (siglip2, siglip2-pas, dinov3, segformer, oneformer,
mask-grounding-dino), the ``config_package`` the model plug-in declares on the worker, and the
``ConfigSpec`` naming them for this repository's suites.

The worker reads them through ``khai_pytorch.ops``'s ``config_package`` (``ops/plugin.py``);
``CONFIG`` is what this repository's suites declare with ``khai.core.cv.config.installed``
(``tests/conftest.py``)."""

from khai.core.cv.api import ConfigSpec

CONFIG = ConfigSpec(name="pytorch", models="khai_pytorch.config.models")

__all__ = ["CONFIG"]
