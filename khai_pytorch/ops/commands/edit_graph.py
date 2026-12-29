# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""``khai-op edit_graph``: an export and a script -> the export with its ONNX graphs changed (``edit_graph.python``)."""
from collections.abc import Sequence
from pathlib import Path
from typing import Any

from khai.core.cv.vocab import ArtifactSchema, Module, Operation
from khai.op.commands import (
    EXPORT_FILE,
    chosen_method,
    command_parser,
    execute,
    named_values,
    read_json,
    staged_document,
    staged_export,
    staged_file,
    staged_samples,
    written,
)
from khai.op.documents import SCHEMA_VERSION
from khai.op.jobs import JobContext

from khai_pytorch.ops.commands.exports import check_output, without_uri, written_export

LOG, REPORT = "edit.log", "edit_graph.json"


def edit_graph(argv: Sequence[str]) -> None:
    """``khai-op edit_graph``: an export -> its folder with changed graphs, ``edit.log`` and ``edit_graph.json`` in
    ``--output``.
    """
    parser = command_parser(
        Operation.EDIT_GRAPH,
        "Change the ONNX graphs of an export with a Python script that defines rewrite(model, **arguments), e.g. to "
        "replace a block with a TensorRT plugin node. Checks the graphs, removes the nodes left without use and "
        f"writes {EXPORT_FILE}, the graphs (what khai-op compile --exported takes), {LOG} (what the script printed) "
        f"and {REPORT} (what changed) into --output.")
    given = parser.add_mutually_exclusive_group(required=True)
    given.add_argument("--exported", type=Path, metavar="PATH",
                       help=f"An export: its folder, its {EXPORT_FILE}, or the export step's result (JSON)")
    given.add_argument("--request", type=Path, help="A GraphEditRequest (JSON); the options below go over it")
    parser.add_argument("--script", type=Path, help="The Python file (required with --exported)")
    parser.add_argument("--arguments", type=Path, help="JSON object of arguments for rewrite")
    parser.add_argument("--argument", action="append", default=[], metavar="NAME=VALUE",
                        help="An argument for rewrite, over --arguments (VALUE: JSON, or plain text)")
    parser.add_argument("--graphs", nargs="*", metavar="NAME", help="The graphs to change (default: every one)")
    parser.add_argument("--new-interface", action="store_true",
                        help="Let the script change a graph's inputs or outputs (names, types, shapes)")
    parser.add_argument("--samples", type=Path, metavar="PATH",
                        help="Compare the outputs before and after on these: a folder of <sample>/<input>.npy files, "
                             "or a JSON list. Not for graphs with plugin nodes")
    parser.add_argument("--device", help="Where the comparison runs: cpu (default), cuda, cuda:1")
    args = parser.parse_args(argv)
    if args.exported and not args.script:
        parser.error("--exported needs --script")

    def run(context: JobContext) -> dict[str, Any]:
        """Change the graphs and write them; the ``GraphEdited`` naming every file."""
        artifacts = context.artifacts
        check_output(args)
        if args.request:
            request = staged_document(args.request, "--request", artifacts)
        else:
            exported, model = staged_export(args.exported, artifacts)
            request = {"schema_version": SCHEMA_VERSION, "model": model, "exported": exported}
        if args.script:
            request["script"] = staged_file(args.script, ArtifactSchema.GRAPH_SCRIPT, artifacts)
        if args.arguments or args.argument:
            request["arguments"] = {**(request.get("arguments") or {}),
                                    **(read_json(args.arguments, "--arguments") if args.arguments else {}),
                                    **named_values(args.argument, "--argument")}
        if args.graphs:
            request["graphs"] = args.graphs
        if args.new_interface:
            request["new_interface"] = True
        if args.samples:
            request["samples"] = staged_samples(args.samples, artifacts)
        if args.device:
            request["config"] = {**(request.get("config") or {}), "device": args.device}
        result = without_uri(chosen_method(Module.EDIT_GRAPH, args).run(request, context))
        return {**result, "exported": written_export(result["exported"], args.output, artifacts),
                "log": written(result["log"], args.output, LOG, artifacts)}

    execute(run, args.output, REPORT)
