# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Mask Grounding DINO network: backbone, transformer, text encoder, heads and losses.

``interface`` is the KHAI-facing surface (load, forward, post-process); the other
modules are adapted upstream network code. Importing this package loads PyTorch.
"""
from khai_pytorch.ops.models.mask_grounding_dino.model.build import MaskGDINOModel
from khai_pytorch.ops.models.mask_grounding_dino.model.interface import forward, load_model, postprocessor

__all__ = ["MaskGDINOModel", "forward", "load_model", "postprocessor"]
