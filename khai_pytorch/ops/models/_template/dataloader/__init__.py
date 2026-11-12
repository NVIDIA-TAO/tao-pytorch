# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Data processing: annotation rows -> model inputs (and training targets)."""
from .dataset import TemplateDataModule

__all__ = ["TemplateDataModule"]
