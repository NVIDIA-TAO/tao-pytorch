# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Command lines shared by every pack's ``scripts/``.

``train``, ``evaluate``, ``infer``, ``export``, ``analyze``, ``embed``, ``mine`` and ``pseudo_label`` build a
job and run the same flow KHAI runs, so their outputs match KHAI's (``export`` reads no data). ``inference``
needs no annotations: it writes one prediction per row in the task's format.

The decision values a flow uses (method params, the embedding space, the COCO protocol: ``resolved``) come from
``--values``, the host-resolved ``{options, scoring}`` that ``python -m khai.core.cv values`` prints; the worker has no defaults
of its own, so a flow that needs a value the file lacks fails with ``ValidationError`` (``invalid_arguments``).
"""
import argparse
import json
from collections.abc import Sequence
from pathlib import Path
from typing import Any

from khai.core.cv.schema import CONTRACT_VERSION
from khai.core.cv.schema.packs import (
    DATASET_MANIFEST_FILE,
    INFERENCE_SCRIPT,
    WORKER_ENTRYPOINT,
    OutputFile,
)
from khai.core.cv.vocab import Device, Method, Module, Operation
from khai.op import flows
from khai.op.components.data import read_rows
from khai.op.loader import discover, load_entry, load_manifest, pack_config
from khai.op.resolved import Resolved

from khai_pytorch.ops.components.inferencer import prediction_serializer

PREDICTIONS = OutputFile.PREDICTIONS.value


def _parser(description: str, data: bool = True) -> argparse.ArgumentParser:
    """The options every pack command line shares (``data``: it reads a dataset)."""
    parser = argparse.ArgumentParser(description=description)
    parser.add_argument("--checkpoint", required=True, type=Path)
    if data:
        parser.add_argument("--data", required=True, type=Path, help=f"{DATASET_MANIFEST_FILE} (one row per sample)")
        parser.add_argument("--images", required=True, type=Path, help="Directory that row file names are relative to")
    parser.add_argument("--output", required=True, type=Path, help="New directory for results")
    parser.add_argument("--config", type=Path, help="Configuration JSON; manifest defaults fill the rest")
    parser.add_argument("--device", choices=Device.values(), help="Override the configured device")
    parser.add_argument("--values", type=Path, help="The host-resolved decision values {options, scoring} (python -m khai.core.cv values)")
    return parser


def _operation_parser(operation: str, title: str) -> argparse.ArgumentParser:
    """The shared options plus the ones ``operation`` adds (epochs, gap options, the mining pool and policy)."""
    parser = _parser(f"{operation.capitalize()} {title} with KHAI's shared flow and scoring.", operation != Operation.EXPORT)
    if operation == Operation.TRAIN:
        parser.add_argument("--epochs", type=int, help="Training epochs (default: the configured value)")
    if operation in {Operation.ANALYZE, Operation.MINE}:
        parser.add_argument("--minimum-iou", type=float, help="Gap option: IoU below which a present mask fails")
    if operation == Operation.MINE:
        parser.add_argument("--pool", required=True, type=Path, help=f"Candidate {DATASET_MANIFEST_FILE}")
        parser.add_argument("--pool-images", required=True, type=Path)
        for name, kind in (("top-k", int), ("max-samples", int), ("similarity-threshold", float)):
            parser.add_argument(f"--{name}", type=kind, help="Mining policy (default: the --values mining params)")
        parser.add_argument("--embedding-space", help="Use rows' precomputed embeddings in this space (default: the model's own)")
        parser.add_argument("--exclude", type=Path, help="JSON list of pool sample ids to skip (already trained)")
    return parser


def _config(args: argparse.Namespace) -> dict[str, Any]:
    """The ``--config`` file's configuration with the ``--device`` override applied."""
    config = json.loads(args.config.read_text()) if args.config else {}
    return {**config, "device": args.device} if args.device else config


def _job_inputs(operation: str, args: argparse.Namespace) -> dict[str, Any]:
    """The job's checkpoint, configuration, output, data (``training`` or ``dataset``), epochs and pool."""
    inputs = {"checkpoint": str(args.checkpoint.resolve()), "config": _config(args), "output": str(args.output.resolve())}
    if operation != Operation.EXPORT:
        data = {"manifest": str(args.data.resolve()), "images": str(args.images.resolve())}
        inputs.update({"training": data} if operation == Operation.TRAIN else {"dataset": data})
    if getattr(args, "epochs", None) is not None:
        inputs["epochs"] = args.epochs
    if operation == Operation.MINE:
        inputs["pool"] = {"manifest": str(args.pool.resolve()), "images": str(args.pool_images.resolve())}
    return inputs


def _values(args: argparse.Namespace) -> dict[str, Any]:
    """The ``--values`` file: the host-resolved ``{options, scoring}`` (empty without one)."""
    return json.loads(args.values.read_text()) if args.values else {}


def _policy(args: argparse.Namespace, values: Resolved) -> dict[str, Any]:
    """``mine``'s policy: the flags given, else the resolved mining params; the embedding space when named."""
    choice = values.method(Module.MINING)
    if choice.name == Method.HYBRID_MINING:
        if args.embedding_space:
            raise ValueError("Hybrid image mining computes its pinned space; use the Python API for cached embeddings")
        given = {"neighbors_per_query": args.top_k, "max_samples": args.max_samples,
                 "min_similarity": args.similarity_threshold}
        return {**choice.params, **{key: value for key, value in given.items() if value is not None}}
    given = {"top_k": args.top_k, "max_samples": args.max_samples, "similarity_threshold": args.similarity_threshold}
    params = values.method(Module.MINING).params if None in given.values() else {}
    policy = {key: params[key] if value is None else value for key, value in given.items()}
    return {**policy, **({"embedding_space": args.embedding_space} if args.embedding_space else {})}


def _job_options(operation: str, args: argparse.Namespace, values: Resolved) -> dict[str, Any]:
    """The job's ``options``: the resolved decision values, gap options and, for ``mine``, the policy and the excluded
    sample ids.
    """
    options = dict(values.options)
    if getattr(args, "minimum_iou", None) is not None:
        options["gap_options"] = {"minimum_iou": args.minimum_iou}
    if operation == Operation.MINE:
        options["policy"] = _policy(args, values)
        if args.exclude:
            options["exclude"] = json.loads(args.exclude.read_text())
    return options


def operation_cli(pack_dir: str | Path, operation: str, argv: Sequence[str] | None = None) -> None:
    """Run one job-based operation of a pack from the command line through the core flow; print its result."""
    manifest = load_manifest(pack_dir)
    args = _operation_parser(operation, manifest["title"]).parse_args(argv)
    values = Resolved.of(_values(args))
    job = {"contract_version": CONTRACT_VERSION, "operation": operation, "model": manifest["id"], "pack": str(Path(pack_dir).resolve()),
           **_job_inputs(operation, args), **({"scoring": dict(values.scoring)} if values.scoring else {})}
    options = _job_options(operation, args, values)
    if options:
        job["options"] = options
    print(json.dumps(flows.run(job), indent=2))


def inference_cli(pack_dir: str | Path, argv: Sequence[str] | None = None) -> None:
    """Predict on rows without scoring; writes ``predictions.jsonl`` (each row's identity and its serialized
    prediction) into ``--output``, a new directory, and prints a summary.
    """
    manifest = load_manifest(pack_dir)
    args = _parser(f"Run {manifest['title']} inference; annotations are not required.").parse_args(argv)
    config = pack_config(manifest, _config(args))
    pack = load_entry(pack_dir, manifest)(manifest, pack_dir, config)
    serialize = prediction_serializer(pack)
    pack.resolved = Resolved.of(_values(args))
    pack.load(str(args.checkpoint))
    args.output.mkdir(parents=True, exist_ok=False)
    count = 0
    with (args.output / PREDICTIONS).open("w") as stream:
        for row in read_rows(args.data):
            stream.write(json.dumps(serialize(row, pack.predict(row, str(args.images)))) + "\n")
            count += 1
    print(json.dumps({"model": manifest["id"], "predictions": str(args.output / PREDICTIONS), "count": count}, indent=2))


def script_main(command: str, argv: Sequence[str]) -> None:
    """Run a pack's script command (``khai-op train --pack DIR ...``): pick the pack, then its CLI."""
    selector = argparse.ArgumentParser(prog=f"{WORKER_ENTRYPOINT} {command}", add_help=False)
    selector.add_argument("--pack", type=Path)
    selector.add_argument("--model")
    chosen, rest = selector.parse_known_args(argv)
    pack = chosen.pack or discover().get(chosen.model)
    if pack is None:
        selector.error("choose a pack with --pack DIR or a built-in --model ID")
    if command == INFERENCE_SCRIPT:
        inference_cli(pack, rest)
    else:
        operation_cli(pack, command, rest)
