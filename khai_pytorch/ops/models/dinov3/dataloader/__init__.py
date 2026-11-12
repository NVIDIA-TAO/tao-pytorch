# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""DINOv3 preprocessing: resize to a square multiple of the 16-pixel patch, ImageNet normalization."""
from khai_pytorch.ops.models.dinov3.dataloader.dataset import DINOv3DataModule

__all__ = ["DINOv3DataModule"]
