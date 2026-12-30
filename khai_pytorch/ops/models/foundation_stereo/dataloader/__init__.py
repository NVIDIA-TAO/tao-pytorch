# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Stereo pair preprocessing: RGB images normalized with the configured mean and standard deviation."""
from khai_pytorch.ops.models.foundation_stereo.dataloader.dataset import FoundationStereoDataModule

__all__ = ["FoundationStereoDataModule"]
