# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""What the exporter and the quantize methods do to ONNX graphs: find nodes by name, cast to FP16, read Q/DQ nodes.

``cast_fp16`` uses ONNX Runtime's converter: on a graph of ten thousand nodes ModelOpt's takes minutes, this one seconds.
"""
import heapq
from collections.abc import Iterable, Mapping, Sequence
from fnmatch import fnmatchcase
from pathlib import Path
from typing import Any

from khai.core.cv.loading import load
from khai.core.cv.vocab import ErrorCode
from khai.core.errors import ValidationError

EXTERNAL_DATA_SUFFIX = ".data"
# A protobuf holds at most 2 GiB: a graph with more weights than this keeps them in an external-data file.
EMBEDDED_LIMIT_BYTES = 1_800_000_000
QUANTIZE, DEQUANTIZE, CONSTANT = "QuantizeLinear", "DequantizeLinear", "Constant"
HALF_QDQ_OPSET = 19   # the first opset whose Q/DQ nodes take FP16
INT8_PEAK = 127       # the largest INT8 value of a symmetric range: peak = scale * 127
STANDARD_DOMAINS = frozenset({"", "ai.onnx"})


def opset(model: Any) -> int:
    """The version of the standard ONNX operators ``model`` uses."""
    return max(entry.version for entry in model.opset_import if entry.domain in STANDARD_DOMAINS)


def plugin_nodes(model: Any) -> list[str]:
    """The nodes of ``model`` that are not standard ONNX operators (they need a TensorRT plugin library)."""
    known = load("onnx.defs:has")
    return [node.name for node in model.graph.node
            if node.domain not in STANDARD_DOMAINS or not known(node.op_type, node.domain)]


def has_qdq(model: Any) -> bool:
    """Whether ``model`` has Q/DQ nodes."""
    return any(node.op_type in (QUANTIZE, DEQUANTIZE) for node in model.graph.node)


def matching(model: Any, patterns: Iterable[str]) -> list[Any]:
    """The nodes of ``model`` whose name matches one of the ``fnmatch`` ``patterns``."""
    patterns = tuple(patterns)
    return [node for node in model.graph.node if any(fnmatchcase(node.name, pattern) for pattern in patterns)]


def check_patterns(models: Iterable[Any], patterns: Mapping[str, Sequence[str]]) -> None:
    """``invalid_arguments`` naming every pattern (by the param that gives it) no node of ``models`` matches: a typo
    would otherwise change nothing without a word.
    """
    names = {node.name for model in models for node in model.graph.node}
    unmatched = [f"{param} {pattern!r}" for param, given in patterns.items() for pattern in given
                 if not any(fnmatchcase(name, pattern) for name in names)]
    if unmatched:
        raise ValidationError(ErrorCode.INVALID_ARGUMENTS.value,
                              f"No node of the graphs matches {', '.join(unmatched)}")


# --- Files ---------------------------------------------------------------------------------------------------------


def save(model: Any, path: Path) -> list[Path]:
    """Write ``model`` to ``path``, check it, and return its external-data file (one ``<name>.data`` beside it, for
    weights over the protobuf limit) or [].
    """
    onnx = load("onnx")
    external = path.with_name(path.name + EXTERNAL_DATA_SUFFIX)
    external.unlink(missing_ok=True)   # onnx appends to an existing one
    path.parent.mkdir(parents=True, exist_ok=True)
    large = _weight_bytes(model) > EMBEDDED_LIMIT_BYTES
    if large:
        onnx.save_model(model, str(path), save_as_external_data=True, all_tensors_to_one_file=True,
                        location=external.name)
    else:
        onnx.save_model(model, str(path))
    onnx.checker.check_model(str(path))
    return [external] if external.exists() else []


def _weight_bytes(model: Any) -> int:
    """The bytes of the weights ``model`` holds in memory."""
    return sum(len(tensor.raw_data) for tensor in model.graph.initializer)


# --- FP16 ----------------------------------------------------------------------------------------------------------


def cast_fp16(model: Any, directory: Path, keep_fp32: Iterable[str] = ()) -> Any:
    """``model`` with its FP32 weights and tensors in FP16. Its inputs and outputs keep their types; so do INT8 layers,
    the nodes named in ``keep_fp32`` (``fnmatch`` patterns) and the operators FP16 does not suit (ONNX Runtime's
    ``DEFAULT_OP_BLOCK_LIST``: ``TopK``, ``Range``, ``Min`` ...). ``directory``: where a large model is written to
    infer its shapes.
    """
    onnx = load("onnx")
    convert = load("onnxruntime.transformers.float16:convert_float_to_float16")
    kept = [node.name for node in matching(model, keep_fp32)]
    large = _weight_bytes(model) > EMBEDDED_LIMIT_BYTES
    if has_qdq(model) and opset(model) < HALF_QDQ_OPSET:
        if large:
            raise ValidationError(ErrorCode.INVALID_ARGUMENTS.value,
                                  f"A graph over 2 GiB with INT8 layers is cast to FP16 from opset {HALF_QDQ_OPSET} on "
                                  f"(this one has {opset(model)}): export it with that opset")
        model = onnx.version_converter.convert_version(model, HALF_QDQ_OPSET)
    if large:
        path = directory / "to-cast.onnx"
        external = save(model, path)
        converted = convert(str(path), keep_io_types=True, node_block_list=kept)
        for file in (path, *external):
            file.unlink()
    else:
        converted = convert(model, keep_io_types=True, node_block_list=kept)
    _sort(converted.graph)
    return converted


def _sort(graph: Any) -> None:
    """Put the nodes of ``graph`` in topological order, keeping their order where it already is one (the converter
    appends the casts it adds). A subgraph's use of an outer tensor counts as its node's.
    """
    nodes = list(graph.node)
    producer = {output: index for index, node in enumerate(nodes) for output in node.output if output}
    users, waiting = [[] for _ in nodes], [0] * len(nodes)
    for index, node in enumerate(nodes):
        for source in {producer[name] for name in _used(node) if name in producer} - {index}:
            users[source].append(index)
            waiting[index] += 1
    ready = [index for index, count in enumerate(waiting) if not count]
    heapq.heapify(ready)
    ordered = []
    while ready:
        index = heapq.heappop(ready)
        ordered.append(nodes[index])
        for user in users[index]:
            waiting[user] -= 1
            if not waiting[user]:
                heapq.heappush(ready, user)
    if len(ordered) != len(nodes):
        raise ValueError(f"graph {graph.name} has a cycle")
    copies = [type(node).FromString(node.SerializeToString()) for node in ordered]
    del graph.node[:]
    graph.node.extend(copies)


def _used(node: Any) -> set[str]:
    """The tensors ``node`` reads, its subgraphs' included."""
    names = {name for name in node.input if name}
    for attribute in node.attribute:
        for graph in (*([attribute.g] if attribute.HasField("g") else []), *attribute.graphs):
            for child in graph.node:
                names |= _used(child)
    return names


# --- Q/DQ nodes ----------------------------------------------------------------------------------------------------


def quantized_nodes(model: Any, graph_name: str) -> list[dict[str, Any]]:
    """Every node of ``model`` that takes a dequantized tensor, as ``components.QuantizedNode`` fields: the largest
    absolute value of each activation (its scale * 127) and the axis its weight has a scale per index of.
    """
    numpy_helper = load("onnx.numpy_helper")
    producers = {output: node for node in model.graph.node for output in node.output}
    constants = {tensor.name: tensor for tensor in model.graph.initializer}
    constants.update({node.output[0]: node.attribute[0].t for node in model.graph.node
                      if node.op_type == CONSTANT and node.attribute[0].HasField("t")})
    found = []
    for node in model.graph.node:
        if node.op_type in (QUANTIZE, DEQUANTIZE):
            continue
        dequantizers = [producers[name] for name in node.input
                        if name in producers and producers[name].op_type == DEQUANTIZE]
        if not dequantizers:
            continue
        activations, weight_axis = {}, None
        for dequantize in dequantizers:
            scale = numpy_helper.to_array(constants[dequantize.input[1]])
            quantize = producers.get(dequantize.input[0])
            tensor = quantize.input[0] if quantize is not None and quantize.op_type == QUANTIZE else dequantize.input[0]
            if not _constant(tensor, producers, constants):
                activations[tensor] = float(scale.max()) * INT8_PEAK
            elif scale.size > 1:
                weight_axis = next((entry.i for entry in dequantize.attribute if entry.name == "axis"), 1)
        found.append({"graph": graph_name, "node": node.name, "op_type": node.op_type, "activations": activations,
                      "weight_axis": weight_axis})
    return found


def _constant(tensor: str, producers: Mapping[str, Any], constants: Mapping[str, Any]) -> bool:
    """Whether ``tensor`` is a weight: a constant, or computed from constants only (e.g. a transposed weight)."""
    pending, seen = [tensor], set()
    while pending:
        name = pending.pop()
        if name in constants or name in seen:
            continue
        seen.add(name)
        node = producers.get(name)
        if node is None or not node.input:
            return False
        pending.extend(entry for entry in node.input if entry)
    return True


__all__ = ["HALF_QDQ_OPSET", "cast_fp16", "check_patterns", "has_qdq", "matching", "opset", "plugin_nodes",
           "quantized_nodes", "save"]
