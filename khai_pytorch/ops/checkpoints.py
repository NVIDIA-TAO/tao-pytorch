# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Read a checkpoint file whatever its name: a Job's inputs are staged by sha256, without a suffix, so a checkpoint's
format is told by its content, never by its file name.
"""
from pathlib import Path
from typing import Any

from safetensors.torch import load_file
import torch

SAFETENSORS_LENGTH_BYTES = 8           # a safetensors file starts with its header's length (little-endian u64) ...
SAFETENSORS_HEADER_START = b"{"        # ... then the JSON header


def is_safetensors(path: str | Path) -> bool:
    """Whether ``path`` holds a safetensors file (by its first bytes)."""
    with Path(path).open("rb") as stream:
        head = stream.read(SAFETENSORS_LENGTH_BYTES + len(SAFETENSORS_HEADER_START))
    length = int.from_bytes(head[:SAFETENSORS_LENGTH_BYTES], "little")
    return head[SAFETENSORS_LENGTH_BYTES:] == SAFETENSORS_HEADER_START and length > 0


def load(path: str | Path) -> Any:
    """A checkpoint file's top-level value: a safetensors file's tensors, else ``torch.load`` (weights only, on the CPU)."""
    if is_safetensors(path):
        return load_file(str(path))
    return torch.load(str(path), map_location="cpu", weights_only=True)


__all__ = ["is_safetensors", "load"]
