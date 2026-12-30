# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""The model configurations in this gear and the ``ConfigSpec`` naming them.

khai has only the configuration of siglip2-pas itself, so its own catalog does not list these models. The
PyTorch image brings them: the model stack's plug-in names ``CONFIG`` (``khai_pytorch.ops.plugin``), so in the
image they are models like siglip2-pas, and a host that wants to use one asks the image about it
(``khai-op describe``). This repository's suites declare ``CONFIG`` with ``khai.core.cv.config.installed``
(``tests/conftest.py``), so they also run where the plug-in is not installed. The FoundationPose worker pack also
includes its composed manifest for running with an explicit pack path."""

from khai.core.cv.config.spec import ConfigSpec

CONFIG = ConfigSpec(name="pytorch", models="khai_pytorch.config.models")

__all__ = ["CONFIG"]
