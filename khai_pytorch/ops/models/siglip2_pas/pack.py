# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""PAS uses SigLIP2's worker components with its own inherited experiment defaults."""
from khai_pytorch.ops.models.siglip2.pack import SigLIP2Pack


class SigLIP2PasPack(SigLIP2Pack):
    """Independent PAS registration sharing the SigLIP2 execution implementation."""
