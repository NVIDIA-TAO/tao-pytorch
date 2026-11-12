# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""OneFormer network and KHAI entry points. Importing loads PyTorch."""
from khai_pytorch.ops.models.oneformer.model.interface import build_network, class_ids, load_network
from khai_pytorch.ops.models.oneformer.model.oneformer import OneFormerModel, semantic_inference

__all__ = ["OneFormerModel", "build_network", "class_ids", "load_network", "semantic_inference"]
