# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""DINOv3 image encoder. Importing loads PyTorch."""
from khai_pytorch.ops.models.dinov3.model.encoder import VARIANTS, DINOv3Encoder, build_encoder

__all__ = ["VARIANTS", "DINOv3Encoder", "build_encoder"]
