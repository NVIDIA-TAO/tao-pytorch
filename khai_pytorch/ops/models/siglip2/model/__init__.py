# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""SigLIP2 image encoder. Importing loads PyTorch."""
from khai_pytorch.ops.models.siglip2.model.encoder import SigLIP2Encoder, build_encoder

__all__ = ["SigLIP2Encoder", "build_encoder"]
