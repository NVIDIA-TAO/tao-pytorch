# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Resolve supported release aliases and stage Hugging Face architecture assets."""
from pathlib import Path

from huggingface_hub import snapshot_download

from khai_pytorch.config.models.siglip2.model import SIGLIP2_VARIANTS, SigLIP2Variant


def release(version: str) -> SigLIP2Variant:
    """The core-declared SigLIP2 release for a ``model.variant`` id."""
    try:
        return SIGLIP2_VARIANTS[version]
    except KeyError:
        raise ValueError(f"Unknown SigLIP2 version: {version}") from None


def snapshot(repo: str, path: str | Path | None = None) -> str | Path:
    """Use a supplied snapshot or download its architecture and processor assets without weights."""
    if path:
        return path
    return snapshot_download(repo, allow_patterns=["*.json", "*.txt", "*.model"])
