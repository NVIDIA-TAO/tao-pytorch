# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Read explicit local image/caption experiment inputs without modifying source data."""
import json
import os
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from khai.op.components.data import child
from khai_pytorch.ops.models.siglip2.utils.experiment import required_path


@dataclass(frozen=True)
class PairDataset:
    """Annotation rows and their common image root for the worker data module."""

    rows: list[dict[str, Any]]
    image_root: Path


def _records(path: Path) -> list[dict[str, Any]]:
    """Read a JSON array or JSON-lines metadata file and reject non-object rows."""
    text = path.read_text()
    values = json.loads(text) if text.lstrip().startswith("[") else [json.loads(line) for line in text.splitlines() if line.strip()]
    if not isinstance(values, list) or any(not isinstance(row, dict) for row in values):
        raise ValueError(f"Expected a list of metadata objects: {path}")
    return values


def _image_names(options: dict[str, Any]) -> tuple[Path, list[str]]:
    """Read explicit image-list order or discover supported images under a staged directory."""
    root = required_path(options["image_dir"], "dataset.image_dir").resolve()
    if not root.is_dir():
        raise ValueError("dataset.image_dir must be a directory")
    if options.get("image_list_file"):
        names = required_path(options["image_list_file"], "dataset.image_list_file").read_text().splitlines()
        names = [name.strip() for name in names if name.strip()]
    else:
        names = sorted(str(path.relative_to(root)) for path in root.rglob("*")
                       if path.suffix.lower() in {".jpg", ".jpeg", ".png", ".webp"})
    return root, names


def _source_rows(options: dict[str, Any], common_root: Path) -> list[dict[str, Any]]:
    """Load captions and explicitly aligned metadata for one configured directory."""
    root, names = _image_names(options)
    captions = required_path(options["caption_dir"] or str(root), "dataset.caption_dir")
    metadata_path = options["attribute_pairs_file"] or options["train_pairs_file"]
    records = _records(required_path(metadata_path, "dataset.pairs_file")) if metadata_path else [{} for _ in names]
    if len(records) != len(names):
        raise ValueError("Pairs metadata must have exactly one row per image-list entry")
    rows = []
    for index, (name, metadata) in enumerate(zip(names, records)):
        image = child(root, name)
        required_path(str(image), "dataset image")
        caption_file = child(captions, str(Path(name).with_suffix(options["caption_file_suffix"])))
        caption = metadata.get("caption") or metadata.get("text")
        if caption is None:
            caption = required_path(str(caption_file), "caption file").read_text().strip()
        if not isinstance(caption, str) or not caption.strip():
            raise ValueError(f"Empty caption at dataset row {index}")
        named_image = metadata.get("file_name", metadata.get("image"))
        if named_image is not None and Path(named_image) != Path(name):
            raise ValueError(f"Metadata/image-list alignment mismatch at row {index}")
        rows.append({**metadata, "file_name": str(image.relative_to(common_root)), "caption": caption})
    return rows


def _common_root(datasets: Sequence[dict[str, Any]]) -> Path:
    """Require staged dataset roots and find their common parent for worker-relative paths."""
    if not datasets:
        raise ValueError("Configure at least one dataset source")
    roots = [required_path(options["image_dir"], "dataset.image_dir").resolve() for options in datasets]
    return Path(os.path.commonpath(roots))


def read_images(datasets: Sequence[dict[str, Any]]) -> PairDataset:
    """Read images for unscored inference without requiring captions or PAS metadata."""
    root = _common_root(datasets)
    rows = []
    for options in datasets:
        source, names = _image_names(options)
        for name in names:
            image = required_path(str(child(source, name)), "dataset image")
            rows.append({"file_name": str(image.relative_to(root))})
    if not rows:
        raise ValueError("The configured dataset has no images")
    return PairDataset(rows, root)


def read_pairs(datasets: Sequence[dict[str, Any]]) -> PairDataset:
    """Resolve configured sources into worker rows; null templates cannot start an operation."""
    root = _common_root(datasets)
    rows = [row for options in datasets for row in _source_rows(options, root)]
    if not rows:
        raise ValueError("The configured dataset has no image/caption pairs")
    return PairDataset(rows, root)
