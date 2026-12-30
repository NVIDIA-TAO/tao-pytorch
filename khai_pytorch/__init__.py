# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""khai-pytorch: the PyTorch part of the KHAI model gear — its ops (the model stack plug-in, packs,
trainers and methods for the operation container). The model gear's steps and decisions on the
host are khai's: khai/skills/model-gear/ and khai.harness.cv.model."""
from importlib.metadata import version

__version__ = version("khai-pytorch")   # the installed khai-pytorch distribution's version
