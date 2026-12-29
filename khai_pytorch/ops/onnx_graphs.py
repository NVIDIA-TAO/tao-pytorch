# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""What the exporter and quantize methods do to ONNX graphs: check node patterns, cast to FP16, read Q/DQ nodes.

``cast_fp16`` uses ONNX Runtime's converter: on a graph of ten thousand nodes ModelOpt's takes minutes, this one
seconds.
"""
import heapq
from collections.abc import Iterable, Mapping
from fnmatch import fnmatchcase
from pathlib import Path
from typing import Any

from khai.core.cv.loading import load
from khai.core.cv.vocab import ErrorCode, Precision
from khai.core.errors import ValidationError

from khai_pytorch.ops.layer_precisions import FLOATING, LayerPrecisions

EXTERNAL_DATA_SUFFIX = ".data"
# A protobuf holds at most 2 GiB: a graph with more weights than this keeps them in an external-data file.
EMBEDDED_LIMIT_BYTES = 1_800_000_000
QUANTIZE, DEQUANTIZE, CONSTANT = "QuantizeLinear", "DequantizeLinear", "Constant"
QDQ = (QUANTIZE, DEQUANTIZE)
HALF_QDQ_OPSET = 19   # the first opset whose Q/DQ nodes take FP16
INT8_PEAK, FP8_PEAK = 127, 448   # the largest value of each type: a symmetric range reaches scale * peak
STANDARD_DOMAINS = frozenset({"", "ai.onnx"})


def opset(model: Any) -> int:
    """The version of the standard ONNX operators ``model`` uses."""
    return max(entry.version for entry in model.opset_import if entry.domain in STANDARD_DOMAINS)


def plugin_nodes(model: Any) -> list[Any]:
    """The nodes of ``model`` that are not standard ONNX operators (they need a TensorRT plugin library)."""
    known = load("onnx.defs:has")
    return [node for node in model.graph.node
            if node.domain not in STANDARD_DOMAINS or not known(node.op_type, node.domain)]


def has_qdq(model: Any) -> bool:
    """Whether ``model`` has Q/DQ nodes."""
    return any(node.op_type in QDQ for node in model.graph.node)


def check_patterns(models: Iterable[Any], patterns: Iterable[str]) -> None:
    """``invalid_arguments`` naming every ``layers`` pattern no node of ``models`` matches: a typo would otherwise
    change nothing without a word.
    """
    names = {node.name for model in models for node in model.graph.node}
    unmatched = [repr(pattern) for pattern in patterns if not any(fnmatchcase(name, pattern) for name in names)]
    if unmatched:
        raise ValidationError(ErrorCode.INVALID_ARGUMENTS.value,
                              f"No node of the graphs matches {', '.join(unmatched)} (layers)")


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


def cast_fp16(model: Any, directory: Path, precisions: LayerPrecisions | None = None) -> Any:
    """``model`` with its FP32 weights and tensors in FP16. Its inputs and outputs keep their types; so do INT8 and FP8
    layers, the nodes ``precisions`` keeps in FP32 and the operators FP16 does not suit (ONNX Runtime's
    ``DEFAULT_OP_BLOCK_LIST``: ``TopK``, ``Range``, ``Min`` ...). ``directory``: where a large model is written to
    infer its shapes.
    """
    onnx = load("onnx")
    convert = load("onnxruntime.transformers.float16:convert_float_to_float16")
    kept = _fp32_nodes(model, precisions) if precisions is not None else []
    large = _weight_bytes(model) > EMBEDDED_LIMIT_BYTES
    if has_qdq(model) and opset(model) < HALF_QDQ_OPSET:
        if large:
            raise ValidationError(ErrorCode.INVALID_ARGUMENTS.value,
                                  f"A graph over 2 GiB with quantized layers is cast to FP16 from opset "
                                  f"{HALF_QDQ_OPSET} on (this one has {opset(model)}): export it with that opset")
        model = onnx.version_converter.convert_version(model, HALF_QDQ_OPSET)
    if large:
        path = directory / "to-cast.onnx"
        external = save(model, path)
        converted = convert(str(path), keep_io_types=True, node_block_list=kept)
        for file in (path, *external):
            file.unlink()
    else:
        converted = convert(model, keep_io_types=True, node_block_list=kept)
    sort(converted.graph)
    return converted


def _fp32_nodes(model: Any, precisions: LayerPrecisions) -> list[str]:
    """The names of the nodes that run in FP32. A quantized one runs at ``precisions.rest`` beside its Q/DQ nodes, and
    Q/DQ nodes go with the nodes they feed: a cast between them would hide the pair from an engine builder.
    """
    asked = {node.name: precisions.of_node(node.name) for node in model.graph.node}
    feeds_fp32 = {name: (precision if precision in FLOATING else precisions.rest) == Precision.FP32
                  for name, precision in asked.items()}
    users: dict[str, list[Any]] = {}
    for node in model.graph.node:
        for name in node.input:
            users.setdefault(name, []).append(node)
    for operator in (DEQUANTIZE, QUANTIZE):   # from the nodes they feed up
        for node in model.graph.node:
            if node.op_type == operator:
                feeds_fp32[node.name] = all(feeds_fp32[user.name] for user in users.get(node.output[0], []))
    return [name for name, kept in feeds_fp32.items() if kept]


def sort(graph: Any) -> None:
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


def prune(model: Any) -> None:
    """Remove from ``model``, whose nodes are sorted, the nodes no output needs, the weights no node reads and the
    shapes recorded for its inner tensors, which a change may have made wrong (a reader infers them again).
    """
    graph = model.graph
    needed, kept = {value.name for value in graph.output}, []
    for node in reversed(graph.node):
        if needed.intersection(node.output):
            kept.append(type(node).FromString(node.SerializeToString()))
            needed |= _used(node)
    weights = [type(tensor).FromString(tensor.SerializeToString()) for tensor in graph.initializer
               if tensor.name in needed]
    del graph.node[:], graph.initializer[:], graph.value_info[:]
    graph.node.extend(reversed(kept))
    graph.initializer.extend(weights)


def _used(node: Any) -> set[str]:
    """The tensors ``node`` reads, its subgraphs' included."""
    names = {name for name in node.input if name}
    for attribute in node.attribute:
        for graph in (*([attribute.g] if attribute.HasField("g") else []), *attribute.graphs):
            for child in graph.node:
                names |= _used(child)
    return names


# --- Q/DQ nodes ----------------------------------------------------------------------------------------------------


def quantized_names(model: Any) -> list[str]:
    """The names of the nodes of ``model`` that take a dequantized tensor."""
    dequantized = {node.output[0] for node in model.graph.node if node.op_type == DEQUANTIZE}
    return [node.name for node in model.graph.node
            if node.op_type not in QDQ and dequantized.intersection(node.input)]


def quantized_nodes(model: Any, graph_name: str) -> list[dict[str, Any]]:
    """Every node of ``model`` that takes a dequantized tensor, as ``components.QuantizedNode`` fields: the largest
    absolute value of each activation (its scale times the type's largest value) and the axis its weight has a scale per
    index of.
    """
    numpy_helper = load("onnx.numpy_helper")
    producers = {output: node for node in model.graph.node for output in node.output}
    constants = {tensor.name: tensor for tensor in model.graph.initializer}
    constants.update({node.output[0]: node.attribute[0].t for node in model.graph.node
                      if node.op_type == CONSTANT and node.attribute[0].HasField("t")})
    found = []
    for node in model.graph.node:
        if node.op_type in QDQ:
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
                fp8 = constants[dequantize.input[2]].data_type == load("onnx").TensorProto.FLOAT8E4M3FN
                activations[tensor] = float(scale.max()) * (FP8_PEAK if fp8 else INT8_PEAK)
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


__all__ = ["CONSTANT", "FP8_PEAK", "HALF_QDQ_OPSET", "INT8_PEAK", "QDQ", "cast_fp16", "check_patterns", "has_qdq",
           "opset", "plugin_nodes", "prune", "quantized_names", "quantized_nodes", "save", "sort"]
