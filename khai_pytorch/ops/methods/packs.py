# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""What model-gear methods share inside a Job: the request's bound pack and samples of a dataset the request names.

A model-gear request carries the bound model (``model``, ``pack``, ``config``: the host's binding) so the method can
load it; its datasets are references the Job staged, written into the Job's workspace before they are read.
"""
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from khai.core.cv.schema.packs import IMAGES_DIR
from khai.op.components.data import read_rows
from khai.op.datasets import DatasetKind, Placement, get_format, materialize_dataset
from khai.op.jobs.jobs import pack_directory
from khai.op.loader import load_entry, load_manifest, pack_config

from khai_pytorch.ops.pack import ModelPack


@dataclass(frozen=True)
class Samples:
    """Dataset rows and the directory their images are in."""

    rows: Sequence[Mapping[str, Any]]
    images: Path


@dataclass(frozen=True)
class DatasetRequest:
    """A dataset a request names: its reference, its role and the workspace directory it is written into."""

    reference: Mapping[str, Any]
    role: str
    directory: str


def open_pack(request: Mapping[str, Any]) -> ModelPack:
    """The request's bound pack, instantiated with its configuration (manifest defaults beneath the request's);
    ValueError when the pack is another model's.
    """
    directory = pack_directory(request)
    manifest = load_manifest(directory)
    if manifest["id"] != request["model"]:
        raise ValueError(f"Request model {request['model']} differs from pack {manifest['id']}")
    return load_entry(directory, manifest)(manifest, directory, pack_config(manifest, request.get("config") or {}))


def samples(context: Any, dataset: DatasetRequest, data_format: str) -> Samples:
    """``dataset`` written into the Job's workspace (verified against its reference), read as rows."""
    placement = Placement(context.workspace / dataset.directory, DatasetKind(dataset.role, data_format))
    directory = materialize_dataset(context.artifacts, dataset.reference, placement)
    return Samples(read_rows(directory / get_format(data_format).manifest), directory / IMAGES_DIR)


__all__ = ["DatasetRequest", "Samples", "open_pack", "samples"]
