# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""What the methods that change the ONNX graphs of an export (``quantize``, ``edit_graph``) share: the input tensors
of its graphs from samples, and the new export with its ``export.json``.
"""
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from khai.core.cv.loading import load
from khai.core.cv.schema.export import ExportMetadata, FileEntry, Graph
from khai.core.cv.validation import file_sha256
from khai.core.cv.vocab import ArtifactSchema, ErrorCode
from khai.core.errors import ValidationError
from khai.op.exported import StagedExport


def invalid(message: str) -> ValidationError:
    """The error of a request or param the method does not take."""
    return ValidationError(ErrorCode.INVALID_ARGUMENTS.value, message)


# --- Samples -------------------------------------------------------------------------------------------------------


def sample_files(samples: Sequence[Mapping[str, Any]], graphs: Sequence[Graph], artifacts: Any
                 ) -> dict[str, list[dict[str, Path]]]:
    """Each graph's inputs from every sample: input name -> ``.npy`` file, checked against the graph."""
    wanted = {tensor.name for graph in graphs for tensor in graph.inputs}
    feeds = {graph.name: [] for graph in graphs}
    for sample in samples:
        given = set(sample["inputs"])
        if given != wanted:
            problems = [f"{text} {', '.join(sorted(names))}" for text, names in
                        (("no", wanted - given), ("unknown", given - wanted)) if names]
            raise invalid(f"sample {sample['id']}: the graphs take {', '.join(sorted(wanted))}: {'; '.join(problems)}")
        files = {name: _file(artifacts, tensor, f"sample {sample['id']}: input {name}")
                 for name, tensor in sample["inputs"].items()}
        for graph in graphs:
            batches = {_batch(files[tensor.name], tensor, sample["id"]) for tensor in graph.inputs}
            if len(batches) > 1:
                raise invalid(f"sample {sample['id']}: its inputs have different batches {sorted(batches)}")
            feeds[graph.name].append({tensor.name: files[tensor.name] for tensor in graph.inputs})
    return feeds


def _file(artifacts: Any, reference: Mapping[str, str], what: str) -> Path:
    """The verified file of ``reference``."""
    try:
        return artifacts.path(reference)
    except FileNotFoundError:
        raise invalid(f"{what} is not staged for this Job") from None
    except ValueError as error:
        raise ValidationError(ErrorCode.CHECKSUM_MISMATCH.value, f"{what}: {error}") from None


def _batch(path: Path, tensor: Any, sample: str) -> int:
    """The size of the first axis of the tensor in ``path``, which has ``tensor``'s element type and shape."""
    numpy = load("numpy")
    try:
        header = numpy.load(path, mmap_mode="r", allow_pickle=False)
    except (OSError, ValueError) as error:
        raise invalid(f"sample {sample}: input {tensor.name} is not an .npy tensor: {error}") from None
    dtype, shape = str(header.dtype), list(header.shape)
    fits = dtype == tensor.dtype and len(shape) == len(tensor.shape) and all(
        size == expected or isinstance(expected, str) for size, expected in zip(shape, tensor.shape))
    if not fits:
        raise invalid(f"sample {sample}: input {tensor.name} is {dtype}{shape}, the graph takes "
                       f"{tensor.dtype}{tensor.shape}")
    return shape[0]


# --- The new export ------------------------------------------------------------------------------------------------


@dataclass(frozen=True)
class Changed:
    """A changed graph: its file, its external data and the fields of its ``export.json`` entry that are new."""

    path: Path
    external: list[Path]
    fields: Mapping[str, Any] = field(default_factory=dict)


def changed_export(staged: StagedExport, exported: Mapping[str, Any], changed: Mapping[str, Changed], artifacts: Any,
                   updates: Mapping[str, Any]) -> dict[str, Any]:
    """The new ``Exported``: ``export.json`` with ``updates`` (``libraries``: more of the producer's), the ``changed``
    graphs (file, external data) and the files that did not change. ``ValueError`` when ``export.json`` would not be
    valid.
    """
    document = staged.metadata.to_json()
    unchanged = {reference["sha256"]: reference for reference in exported["files"]}
    files = []
    for graph in document["graphs"]:
        entries = [graph["file"], *graph.get("external_data", [])]
        if graph["name"] not in changed:
            files += [unchanged[entry["sha256"]] for entry in entries]
            continue
        change = changed[graph["name"]]
        folder = Path(graph["file"]["path"]).parent
        graph.update(change.fields, file=_entry(change.path, graph["file"]["path"]),
                     external_data=[_entry(item, (folder / item.name).as_posix()) for item in change.external])
        files.append(artifacts.put_file(change.path, ArtifactSchema.ONNX_MODEL))
        files += [artifacts.put_file(item, ArtifactSchema.ONNX_DATA) for item in change.external]
    files += [unchanged[entry["sha256"]] for entry in document.get("sidecars", [])]
    updates = dict(updates)
    libraries = {**document["producer"].get("libraries", {}), **updates.pop("libraries", {})}
    document.update(updates, producer={**document["producer"], "libraries": libraries})
    document = ExportMetadata.check(document, "export metadata")
    return {"schema_version": 1, "metadata": artifacts.put_json(document, ArtifactSchema.EXPORT_METADATA),
            "files": files, "provenance": {**exported.get("provenance", {}), "checkpoint": staged.checkpoint}}


def _entry(path: Path, relative: str) -> dict[str, Any]:
    return dict(FileEntry.check({"path": relative, "sha256": file_sha256(path), "size_bytes": path.stat().st_size}))


__all__ = ["Changed", "changed_export", "invalid", "sample_files"]
