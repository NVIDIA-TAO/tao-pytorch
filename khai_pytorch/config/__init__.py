# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""The model gear's contribution to the configuration: the ``khai.config`` declaration and the
per-model configuration packages it points at."""

from khai.core.cv.config.spec import ConfigSpec

CONFIG = ConfigSpec(name="pytorch", models="khai_pytorch.config.models")

__all__ = ["CONFIG"]
