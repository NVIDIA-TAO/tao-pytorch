# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""FoundationPose BOP training data and paired RGB-D candidate rendering."""
from khai_pytorch.ops.models.foundationpose.dataloader.dataset import BOPDataset
from khai_pytorch.ops.models.foundationpose.dataloader.render import render_pairs

__all__ = ["BOPDataset", "render_pairs"]
