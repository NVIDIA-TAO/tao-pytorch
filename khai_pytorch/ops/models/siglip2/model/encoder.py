# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""The SigLIP2 encoder: the shared backbone (``models/backbones/siglip2.py``) with this pack's weight reading."""
from khai_pytorch.ops.models.backbones.siglip2 import SigLIP2Encoder, siglip2
from khai_pytorch.ops.models.siglip2.utils.checkpoint import read_state_dict


def build_encoder(version, snapshot, checkpoint=None):
    """A ``SigLIP2Encoder`` built from the ``snapshot`` folder's config; weights strictly from ``checkpoint``, else
    uninitialized (the snapshot holds no weights).
    """
    encoder = siglip2(version, snapshot)
    if checkpoint is not None:
        encoder.inner.load_state_dict(read_state_dict(checkpoint), strict=True)
    return encoder


__all__ = ["SigLIP2Encoder", "build_encoder"]
