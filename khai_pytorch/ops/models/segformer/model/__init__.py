# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""SegFormer network (MiT encoder + all-MLP decoder) and its KHAI interface. Importing loads PyTorch."""
from khai_pytorch.ops.models.segformer.model.interface import build_network, class_ids, load_network
from khai_pytorch.ops.models.segformer.model.segformer import SegFormer

__all__ = ["SegFormer", "build_network", "class_ids", "load_network"]
