# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Change the ONNX graphs of an export with a Python script (``GraphEditRequest`` -> ``GraphEdited``).

The script's ``rewrite(model, **arguments)`` runs in a process of its own (``runner.py``) for each graph. The method
then does what every edit needs, so that the script does not have to: it sorts the nodes, removes those no output
needs any more with their weights, declares the operator sets of plugin nodes, checks the graph and its inputs and
outputs, compares the outputs on samples and writes the new ``export.json``.

The script may be an agent's. It gets no variable of the Job's environment but the search paths (no credentials) and is
stopped at the time limit; besides that, the container is what bounds what it can do.
"""
import json
import os
import signal
import subprocess
import sys
from collections import Counter
from collections.abc import Iterable, Mapping
from importlib import metadata as distributions
from io import BytesIO
from pathlib import Path
from typing import Any

from khai.core.cv.loading import load
from khai.core.cv.schema.components import GraphEdited, GraphEditRequest
from khai.core.cv.schema.export import Graph
from khai.core.cv.vocab import ArtifactSchema, Device, ErrorCode, Method
from khai.core.errors import KhaiError, ValidationError
from khai.op.documents import SCHEMA_VERSION
from khai.op.exported import StagedExport, select_graphs, stage_export
from khai.op.registry import register

from khai_pytorch.ops import onnx_graphs
from khai_pytorch.ops.graph_exports import Changed, changed_export, invalid, sample_files
from khai_pytorch.ops.methods.edit_graph.base import EditGraphMethod
from khai_pytorch.ops.methods.edit_graph.compare import differences

RUNNER = Path(__file__).with_name("runner.py")
SCRIPT_FILE, ARGUMENTS_FILE, RETURNED_FILE = "rewrite.py", "arguments.json", "returned.onnx"
EDIT_FOLDER, EDITED_FOLDER = "editing", "edited"
KEPT_VARIABLES = ("PATH", "LD_LIBRARY_PATH", "LANG", "LC_ALL")
SHOWN_LINES = 25  # of what a failed script printed, in the error
PLUGIN_OPSET = 1


@register(Method.PYTHON)
class Python(EditGraphMethod):
    """Change the ONNX graphs of an export with a Python script."""

    def run(self, request: Mapping[str, Any], context: Any) -> dict[str, Any]:
        """The ``GraphEdited``: the new export, what changed in each graph and what the script printed.

        ``invalid_arguments`` outside a Job, for an invalid request, an export of another model, a script that fails,
        changes nothing or makes a graph that is not valid, has other inputs or outputs (without ``new_interface``) or
        does not run on the samples; ``op_failed`` when the script passes ``timeout_s``.
        """
        if context is None:
            raise invalid("edit_graph.python runs inside a Job: it reads the export and the script there")
        try:
            parsed = GraphEditRequest.parse(request, "graph edit request")
        except ValueError as error:
            raise invalid(str(error)) from None
        staged = stage_export(request["exported"], context.artifacts, context.workspace)
        if staged.metadata.model != parsed.model:
            raise invalid(f"The export is of {staged.metadata.model}, the request of {parsed.model}")
        graphs = select_graphs(staged.metadata, parsed.graphs)
        feeds = sample_files(request.get("samples") or [], graphs, context.artifacts)
        folder = context.workspace / EDIT_FOLDER
        folder.mkdir()
        (folder / SCRIPT_FILE).write_bytes(_script(parsed.script.to_json(), context.artifacts))
        (folder / ARGUMENTS_FILE).write_text(json.dumps(parsed.arguments))

        changed, reports, logs, opsets = {}, [], [], []
        for graph in graphs:
            source, target = staged.graph_file(graph), context.workspace / EDITED_FOLDER / graph.file.path
            logs.append(_run_script(folder, source, graph.name, self.params["timeout_s"]))
            before, after = load("onnx").load(str(source)), load("onnx").load(str(folder / RETURNED_FILE))
            if after.graph == before.graph and after.opset_import == before.opset_import:
                raise invalid(f"graph {graph.name}: the script changed nothing")
            _tidy(after, graph.name)
            fields = _interface(before, after, graph, parsed.new_interface)
            changed[graph.name] = Changed(target, _saved(after, target, graph.name), fields)
            report = _report(before, after, graph.name)
            if parsed.samples:
                device = parsed.config.get("device") or Device.CPU.value
                _check_runs(report)
                report["differences"] = differences(source, target, graph.name, feeds[graph.name], device)
            reports.append(report)
            opsets.append(onnx_graphs.opset(after))

        edit = {"export": staged.digest, "graphs": [graph.name for graph in graphs], "script": parsed.script.sha256,
                "arguments": parsed.arguments}
        updates = {"edits": [*(done.to_json() for done in staged.metadata.edits), edit],
                   "opset_version": max(staged.metadata.opset_version, *opsets),
                   "libraries": {"onnx": distributions.version("onnx")}}
        if parsed.new_interface:
            updates["batch_size"] = _batch_size(staged, changed)
        try:
            exported = changed_export(staged, request["exported"], changed, context.artifacts, updates)
        except ValueError as error:
            raise invalid(f"The changed graphs do not fit export.json: {error}") from None
        result = {
            "schema_version": SCHEMA_VERSION, "exported": exported, "graphs": reports, "samples": len(parsed.samples),
            "log": context.artifacts.put_stream(BytesIO("".join(logs).encode()), ArtifactSchema.OPERATION_LOG),
            "provenance": {"method": f"edit_graph.{self.name}", "script": parsed.script.sha256,
                           "arguments": parsed.arguments, "params": dict(self.params),
                           "source": request["exported"]["metadata"]},
        }
        return dict(GraphEdited.check(result, "graph edit result"))


def _script(reference: Mapping[str, str], artifacts: Any) -> bytes:
    """The bytes of the request's script."""
    try:
        return artifacts.path(reference).read_bytes()
    except FileNotFoundError:
        raise invalid("The script is not staged for this Job") from None
    except ValueError as error:
        raise ValidationError(ErrorCode.CHECKSUM_MISMATCH.value, f"script: {error}") from None


def _run_script(folder: Path, source: Path, name: str, timeout_s: float) -> str:
    """Run the script in ``folder`` on the graph in ``source`` into ``RETURNED_FILE``; what it printed."""
    returned = folder / RETURNED_FILE
    returned.unlink(missing_ok=True)
    command = [sys.executable, "-I", "-B", str(RUNNER), SCRIPT_FILE, str(source), str(returned), ARGUMENTS_FILE]
    environment = {key: os.environ[key] for key in KEPT_VARIABLES if key in os.environ}
    # in a session of its own, so that the time limit ends the processes the script started too
    process = subprocess.Popen(command, cwd=folder, env={**environment, "HOME": str(folder), "TMPDIR": str(folder)},
                               stdin=subprocess.DEVNULL, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                               text=True, errors="replace", start_new_session=True)
    try:
        printed, _ = process.communicate(timeout=timeout_s)
    except subprocess.TimeoutExpired:
        os.killpg(process.pid, signal.SIGKILL)
        printed, _ = process.communicate()
        raise KhaiError(ErrorCode.OP_FAILED.value, f"graph {name}: the script was stopped after {timeout_s} s "
                        f"(timeout_s){_tail(printed)}") from None
    if process.returncode or not returned.is_file():
        raise invalid(f"graph {name}: the script failed (exit code {process.returncode}){_tail(printed)}")
    return f"--- graph {name}\n{printed}"


def _tail(printed: str) -> str:
    """The end of what the script printed, for an error."""
    lines = printed.strip().splitlines()[-SHOWN_LINES:]
    return "".join(f"\n{line}" for line in lines)


# --- The changed graph ---------------------------------------------------------------------------------------------


def _tidy(model: Any, name: str) -> None:
    """Sort the nodes of ``model``, remove what no output needs and declare the operator set of every plugin node."""
    try:
        onnx_graphs.sort(model.graph)
    except ValueError as error:
        raise invalid(f"graph {name}: {error}") from None
    onnx_graphs.prune(model)
    declared = {entry.domain for entry in model.opset_import}
    for domain in sorted({node.domain for node in onnx_graphs.plugin_nodes(model)} - declared):
        model.opset_import.append(load("onnx").helper.make_opsetid(domain, PLUGIN_OPSET))


def _saved(model: Any, target: Path, name: str) -> list[Path]:
    """``model`` written to ``target`` and checked; its external-data file, if any."""
    try:
        return onnx_graphs.save(model, target)
    except load("onnx.checker:ValidationError") as error:
        raise invalid(f"graph {name}: the script made a graph that is not valid ONNX: {error}") from None


def _report(before: Any, after: Any, name: str) -> dict[str, Any]:
    """The ``EditedGraph`` of a change, without the differences."""
    operators = Counter(node.op_type for node in after.graph.node)
    operators.subtract(Counter(node.op_type for node in before.graph.node))
    return {"graph": name, "nodes_before": len(before.graph.node), "nodes_after": len(after.graph.node),
            "operators": {operator: count for operator, count in sorted(operators.items()) if count},
            "plugin_nodes": [{"node": node.name or node.output[0], "op_type": node.op_type, "domain": node.domain}
                             for node in onnx_graphs.plugin_nodes(after)]}


def _check_runs(report: Mapping[str, Any]) -> None:
    """``invalid_arguments`` for samples with a graph ONNX Runtime cannot run."""
    if report["plugin_nodes"]:
        plugins = sorted({node["op_type"] for node in report["plugin_nodes"]})
        raise invalid(f"graph {report['graph']}: ONNX Runtime cannot run plugin nodes ({', '.join(plugins)}): leave "
                      "the samples out, and compare the engines' outputs (run_engine)")


# --- Inputs and outputs --------------------------------------------------------------------------------------------


def _tensors(values: Iterable[Any]) -> list[dict[str, Any]]:
    """``{name, dtype, shape}`` of graph inputs or outputs (a dynamic axis by its name, one without a name as '')."""
    dtype = load("onnx.helper:tensor_dtype_to_np_dtype")
    return [{"name": value.name, "dtype": str(dtype(value.type.tensor_type.elem_type)),
             "shape": [axis.dim_value if axis.HasField("dim_value") else axis.dim_param
                       for axis in value.type.tensor_type.shape.dim]} for value in values]


def _interface(before: Any, after: Any, graph: Graph, new: bool) -> dict[str, Any]:
    """The ``export.json`` fields of ``graph`` that a new interface changes; none for the interface it had.
    ``invalid_arguments`` for another one unless it is ``new``.
    """
    was, now = ([_tensors(model.graph.input), _tensors(model.graph.output)] for model in (before, after))
    if was == now:
        return {}
    if not new:
        changes = [f"{_text(old)} -> {_text(fresh)}" for old, fresh in zip(was, now, strict=True) if old != fresh]
        raise invalid(f"graph {graph.name}: the script changed the graph's inputs or outputs ({'; '.join(changes)}); "
                      "set new_interface if it should")
    roles = {tensor.name: tensor.role for tensor in (*graph.inputs, *graph.outputs)}
    inputs, outputs = ([{**tensor, **({"role": roles[tensor["name"]]} if tensor["name"] in roles else {})}
                        for tensor in tensors] for tensors in now)
    shapes = {tensor["name"]: tensor["shape"] for tensor in (*inputs, *outputs)}
    return {"inputs": inputs, "outputs": outputs,
            "preprocess": [_resized(step.to_json(), shapes) for step in graph.preprocess],
            "embeddings": [{**space.to_json(), "dim": shapes[space.output][-1]} if space.output in shapes
                           else space.to_json() for space in graph.embeddings]}


def _text(tensors: Iterable[Mapping[str, Any]]) -> str:
    return ", ".join(f"{tensor['name']} {tensor['dtype']}{tensor['shape']}" for tensor in tensors)


def _resized(step: dict[str, Any], shapes: Mapping[str, list[Any]]) -> dict[str, Any]:
    """An image's preprocessing step with the size its input has now."""
    shape = shapes.get(step.get("input"))
    if shape is None or len(shape) != 4:
        return step
    height, width = shape[1:3] if step.get("layout") == "NHWC" else shape[2:4]
    return {**step, "height": height, "width": width}


def _batch_size(staged: StagedExport, changed: Mapping[str, Changed]) -> int:
    """The ``batch_size`` of the new ``export.json``: the first axis every input has, or -1 for a dynamic one."""
    sizes = set()
    for graph in staged.metadata.graphs:
        fields = changed[graph.name].fields if graph.name in changed else {}
        shapes = ([tensor["shape"] for tensor in fields["inputs"]] if "inputs" in fields
                  else [tensor.shape for tensor in graph.inputs])
        sizes |= {shape[0] for shape in shapes if shape}
    if any(isinstance(size, str) for size in sizes):
        return -1
    return sizes.pop() if len(sizes) == 1 else staged.metadata.batch_size


__all__ = ["Python"]
