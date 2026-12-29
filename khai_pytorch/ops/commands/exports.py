# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""What the commands that change an export share: the folder they may write to and the files of the new export."""
import argparse
from collections.abc import Mapping
from pathlib import Path
from typing import Any

from khai.core.cv.schema.export import parse_export_metadata
from khai.core.cv.vocab import ErrorCode
from khai.core.errors import ValidationError
from khai.op.commands import EXPORT_FILE, written
from khai.op.jobs import JobArtifacts


def check_output(args: argparse.Namespace) -> None:
    """``--output`` is not the folder of the export: the new files would take the place of its own."""
    if args.exported is None:
        return
    folder = args.exported if args.exported.is_dir() else args.exported.parent
    if (folder / EXPORT_FILE).exists() and args.output.resolve() == folder.resolve():
        raise ValidationError(ErrorCode.INVALID_ARGUMENTS.value,
                              f"--output {args.output} is the export itself; choose another folder")


def written_export(exported: Mapping[str, Any], output: Path, artifacts: JobArtifacts) -> dict[str, Any]:
    """The files of an ``Exported`` written into ``output`` under their paths in ``export.json``; the ``Exported``
    naming them there.
    """
    references = {reference["sha256"]: reference for reference in exported["files"]}
    metadata = parse_export_metadata(artifacts.read_json(exported["metadata"]))
    entries = [entry for graph in metadata.graphs for entry in (graph.file, *graph.external_data)]
    files = [written(references[entry.sha256], output, entry.path, artifacts)
             for entry in (*entries, *metadata.sidecars)]
    return {**exported, "files": files, "metadata": written(exported["metadata"], output, EXPORT_FILE, artifacts)}


def without_uri(result: Mapping[str, Any]) -> dict[str, Any]:
    """``result`` with no URI for its source: that was the staged copy, gone when the command ends."""
    source = {key: value for key, value in result["provenance"]["source"].items() if key != "uri"}
    return {**result, "provenance": {**result["provenance"], "source": source}}


__all__ = ["check_output", "without_uri", "written_export"]
