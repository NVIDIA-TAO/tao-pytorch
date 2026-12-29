# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""``khai-op quantize``: an export or a checkpoint -> the same, quantized (the ``quantize`` methods)."""
import argparse
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

from khai.core.cv.schema.export import parse_export_metadata
from khai.core.cv.schema.packs import OutputFile
from khai.core.cv.vocab import ArtifactSchema, ErrorCode, Module, Operation, Role
from khai.core.errors import ValidationError
from khai.op import registry
from khai.op.commands import (
    EXPORT_FILE,
    chosen_method,
    command_parser,
    execute,
    read_json,
    staged,
    staged_document,
    staged_export,
    staged_file,
    staged_samples,
    written,
)
from khai.op.components.data import read_rows
from khai.op.datasets import get_format
from khai.op.documents import SCHEMA_VERSION
from khai.op.jobs import JobArtifacts, JobContext
from khai.op.jobs.jobs import pack_directory
from khai.op.loader import load_manifest

QUANTIZED_CHECKPOINT = OutputFile.QUANTIZED_CHECKPOINT.value
REPORT = "quantize.json"


def quantize(argv: Sequence[str]) -> None:
    """``khai-op quantize``: an export -> its folder with quantized graphs, or a checkpoint -> the quantized one, and
    ``quantize.json`` in ``--output``.
    """
    parser = _parser()
    args = parser.parse_args(argv)
    if args.checkpoint and not (args.model or args.pack):
        parser.error("--checkpoint needs --model or --pack")

    def run(context: JobContext) -> dict[str, Any]:
        """Quantize the model and write it; the ``Quantized`` naming every file."""
        artifacts, method = context.artifacts, chosen_method(Module.QUANTIZE, args)
        if args.request:
            request = staged_document(args.request, "--request", artifacts)
            if request.get("checkpoint"):   # ``staged_document`` leaves a checkpoint where it is
                request["checkpoint"] = staged(request["checkpoint"], args.request.parent, artifacts)
        elif args.exported:
            exported, model = staged_export(args.exported, artifacts)
            request = {"schema_version": SCHEMA_VERSION, "model": model, "exported": exported}
        else:
            request = _checkpoint_request(args, artifacts)
        if args.samples:
            request["samples"] = staged_samples(args.samples, artifacts)
        if args.graphs:
            request["graphs"] = args.graphs
        if args.config or args.device:
            config = read_json(args.config, "--config") if args.config else request.get("config") or {}
            request["config"] = {**config, **({"device": args.device} if args.device else {})}
        _check_output(args)
        return _written(method.run(request, context), args.output, artifacts)

    execute(run, args.output, REPORT)


def _parser() -> argparse.ArgumentParser:
    """The options of ``khai-op quantize``."""
    parser = command_parser(
        Operation.QUANTIZE,
        "Quantize the ONNX graphs of an export, or a checkpoint, to FP16, INT8 or FP8 per layer: --param "
        "precision=fp16 for every layer, --param layers='[{\"match\": [\"/head/*\"], \"precision\": \"int8\"}]' for "
        "others. INT8 and FP8 are calibrated on --samples (an export) or "
        f"--calibration (a checkpoint). Writes {REPORT} into --output, with {EXPORT_FILE} and the graphs (what "
        f"khai-op compile --exported takes) or {QUANTIZED_CHECKPOINT} (what khai-op export --checkpoint takes).")
    given = parser.add_mutually_exclusive_group(required=True)
    given.add_argument("--exported", type=Path, metavar="PATH",
                       help=f"An export: its folder, its {EXPORT_FILE}, or the export step's result (JSON)")
    given.add_argument("--checkpoint", type=Path, help="A checkpoint of --model / --pack")
    given.add_argument("--request", type=Path, help="A QuantizeRequest (JSON); the options below go over it")
    parser.add_argument("--method", choices=[name for _, name in registry.names(Module.QUANTIZE)],
                        help="How to quantize (default: the --values method, else khai's default)")
    parser.add_argument("--samples", type=Path, metavar="PATH",
                        help="An export's calibration samples: a folder of <sample>/<input>.npy files, or a JSON list")
    parser.add_argument("--graphs", nargs="*", metavar="NAME",
                        help="The export's graphs to quantize (default: every one)")
    model = parser.add_mutually_exclusive_group()
    model.add_argument("--model", metavar="ID", help="The checkpoint's model, a built-in pack")
    model.add_argument("--pack", type=Path, metavar="DIR", help="The checkpoint's model pack")
    parser.add_argument("--config", type=Path, help="The model's configuration (JSON); manifest defaults fill the rest")
    parser.add_argument("--calibration", type=Path, metavar="FOLDER",
                        help="A checkpoint's calibration dataset, prepared in the pack's data format")
    parser.add_argument("--device", help="Where to calibrate: cuda (default), cuda:1, cpu")
    return parser


def _checkpoint_request(args: argparse.Namespace, artifacts: JobArtifacts) -> dict[str, Any]:
    """The request that quantizes ``--checkpoint``, calibrated on the ``--calibration`` folder."""
    pack = str(args.pack.resolve()) if args.pack else ""
    manifest = load_manifest(pack_directory({"model": args.model, "pack": pack}))
    request = {"schema_version": SCHEMA_VERSION, "model": manifest["id"], "pack": pack,
               "checkpoint": staged_file(args.checkpoint, ArtifactSchema.CHECKPOINT, artifacts)}
    if args.calibration:
        request.update(calibration=_dataset(args.calibration, manifest["data_format"], artifacts),
                       calibration_role=Role.CALIBRATION.value)
    return request


def _dataset(folder: Path, data_format: str, artifacts: JobArtifacts) -> dict[str, str]:
    """The prepared dataset in ``folder`` as a Job gets it: a snapshot of its manifest and the files its rows name."""
    layout = get_format(data_format)
    if not (folder / layout.manifest).is_file():
        raise ValidationError(ErrorCode.INVALID_ARGUMENTS.value, f"--calibration {folder}: no {layout.manifest}")
    names = {layout.manifest}
    for row in read_rows(folder / layout.manifest):
        names |= layout.assets(row)
    files = {name: staged_file(folder / name, ArtifactSchema.DATASET_FILE, artifacts) for name in sorted(names)}
    return artifacts.put_json({"schema_version": SCHEMA_VERSION, "role": Role.CALIBRATION.value, "format": data_format,
                               "manifest": layout.manifest, "files": files}, ArtifactSchema.DATASET)


def _check_output(args: argparse.Namespace) -> None:
    """``--output`` is not the folder of the export: the new files would take the place of its own."""
    if args.exported is None:
        return
    folder = args.exported if args.exported.is_dir() else args.exported.parent
    if (folder / EXPORT_FILE).exists() and args.output.resolve() == folder.resolve():
        raise ValidationError(ErrorCode.INVALID_ARGUMENTS.value,
                              f"--output {args.output} is the export itself; choose another folder")


def _written(result: Mapping[str, Any], output: Path, artifacts: JobArtifacts) -> dict[str, Any]:
    """The files of a ``Quantized`` written into ``output`` (an export's under their paths in ``export.json``); the
    ``Quantized`` naming them there. Its source keeps no URI: that was the staged copy, gone when the command ends.
    """
    source = {key: value for key, value in result["provenance"]["source"].items() if key != "uri"}
    result = {**result, "provenance": {**result["provenance"], "source": source}}
    if result.get("checkpoint"):
        return {**result, "checkpoint": written(result["checkpoint"], output, QUANTIZED_CHECKPOINT, artifacts)}
    exported = result["exported"]
    references = {reference["sha256"]: reference for reference in exported["files"]}
    metadata = parse_export_metadata(artifacts.read_json(exported["metadata"]))
    entries = [entry for graph in metadata.graphs for entry in (graph.file, *graph.external_data)]
    files = [written(references[entry.sha256], output, entry.path, artifacts)
             for entry in (*entries, *metadata.sidecars)]
    return {**result, "exported": {**exported, "files": files,
                                   "metadata": written(exported["metadata"], output, EXPORT_FILE, artifacts)}}
