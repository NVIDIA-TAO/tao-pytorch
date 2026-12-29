# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Quantize the ONNX graphs of an export (``QuantizeRequest.exported``): new graphs and a new ``export.json``.

``quantize_export`` lays the export out, checks it, the name patterns and the calibration samples, puts Q/DQ nodes into
each selected graph (``onnx_qdq``), casts the layers that run in FP16 and stores the changed graphs. Graphs that were
not selected and the sidecars stay the files they were. The graphs keep their file names, inputs and outputs.
"""
import hashlib
from collections.abc import Mapping, Sequence
from glob import escape
from importlib import metadata as distributions
from pathlib import Path
from typing import Any

from khai.core.cv.loading import load
from khai.core.cv.schema.components import Quantized
from khai.core.cv.schema.export import ExportMetadata, FileEntry, Graph, Quantization
from khai.core.cv.validation import canonical_json, file_sha256
from khai.core.cv.vocab import ArtifactSchema, Device, ErrorCode, Precision, QuantizedPrecision, Role
from khai.core.errors import KhaiError, ValidationError
from khai.op.exported import StagedExport, select_graphs, stage_export

from khai_pytorch.ops import onnx_graphs
from khai_pytorch.ops.layer_precisions import LayerPrecisions
from khai_pytorch.ops.methods.quantize import onnx_qdq
from khai_pytorch.ops.methods.quantize.calibration import TOOL, algorithm_options, invalid, picked

QUANTIZED_FOLDER, CAST_FOLDER = "quantized", "casting"
MODELOPT, ONNXRUNTIME = "nvidia-modelopt", "onnxruntime"
RUNTIME_DISTRIBUTIONS = ("onnxruntime-gpu", ONNXRUNTIME)
PRODUCER_LIBRARIES = ("onnx", MODELOPT)


def quantize_export(method: str, precisions: LayerPrecisions, params: Mapping[str, Any], request: Mapping[str, Any],
                    context: Any) -> dict[str, Any]:
    """The ``Quantized`` result of giving the nodes of the request's export their ``precisions``. ``params``: the
    calibration's. ``invalid_arguments`` for an export of another model or one that is quantized already, options an
    export does not take, a pattern no node matches or samples that do not fit the graphs.
    """
    staged = stage_export(request["exported"], context.artifacts, context.workspace)
    if staged.metadata.model != request["model"]:
        raise invalid(f"The export is of {staged.metadata.model}, the request of {request['model']}")
    graphs = select_graphs(staged.metadata, request.get("graphs") or [])
    _check_export(staged.metadata, precisions, params)
    onnx = load("onnx")
    sources = {graph.name: onnx.load(str(staged.graph_file(graph)), load_external_data=False) for graph in graphs}
    onnx_graphs.check_patterns(sources.values(), precisions.patterns)
    samples = _samples(request, precisions, params)
    feeds = _feeds(samples, graphs, context.artifacts)
    device = (request.get("config") or {}).get("device") or Device.CUDA.value
    options = onnx_qdq.Options(precisions, params["algorithm"], device)
    if precisions.selective and not any(onnx_qdq.asked(model, precisions) for model in sources.values()):
        raise invalid(f"layers leaves no node in {precisions.lowest}: it takes {', '.join(onnx_qdq.WEIGHTED)} nodes")

    changed, nodes, opsets = {}, [], []
    for graph in graphs:
        source, target = staged.graph_file(graph), context.workspace / QUANTIZED_FOLDER / graph.file.path
        if precisions.calibrated and (not precisions.selective or onnx_qdq.asked(sources[graph.name], precisions)):
            model = onnx_qdq.quantize(source, target, feeds[graph.name], options)
        else:
            model = onnx.load(str(source))
        nodes += onnx_graphs.quantized_nodes(model, graph.name)
        if Precision.FP16 in precisions.floating:
            model = onnx_graphs.cast_fp16(model, context.workspace / CAST_FOLDER, precisions)
        _check_interface(model, graph)
        opsets.append(onnx_graphs.opset(model))
        changed[graph.name] = (target, onnx_graphs.save(model, target))

    record = {"precision": precisions.lowest.value, "method": method, "explicit": precisions.calibrated,
              **precisions.record, "excluded": [], "export": staged.digest}
    if precisions.calibrated:
        record.update(tool=TOOL, tool_version=load("modelopt").__version__, per_channel_weights=True, calibration={
            "dataset": _samples_digest(request["samples"]), "role": Role.CALIBRATION.value, "samples": len(samples),
            **algorithm_options(params)})
    else:
        record.update(tool=ONNXRUNTIME, tool_version=runtime_version())
    exported = _store(staged, request["exported"], changed, context.artifacts,
                      {"quantization": _combined(staged, record),
                       "opset_version": max(staged.metadata.opset_version, *opsets)})
    result = {"schema_version": 1, "exported": exported, "precision": record["precision"], "method": method,
              "default_precision": record["default_precision"], "layers": record["layers"], "excluded": [],
              "calibration": record.get("calibration"), "nodes": nodes,
              "provenance": {**{key: record[key] for key in ("tool", "tool_version", "explicit")},
                             "source": request["exported"]["metadata"]}}
    return dict(Quantized.check(result, "quantize result"))


def _check_export(metadata: ExportMetadata, precisions: LayerPrecisions, params: Mapping[str, Any]) -> None:
    """An export with layers left to change, and options ModelOpt has for ONNX graphs."""
    done = metadata.quantization
    if not precisions.calibrated:
        if done is not None and (done.precision == QuantizedPrecision.FP16 or done.default_precision and Precision.FP16
                                 in LayerPrecisions.recorded(done.to_json()).floating):
            raise invalid("The export's graphs are in FP16 already")
        return
    if done is not None:
        raise invalid(f"The export is quantized already ({done.precision}); quantize the floating-point one")
    if params["algorithm"] not in onnx_qdq.ALGORITHMS:
        raise invalid(f"An export is calibrated with {' or '.join(onnx_qdq.ALGORITHMS)}, not {params['algorithm']}")
    if not params["per_channel_weights"]:
        raise invalid("An export's weights always have a scale per channel (per_channel_weights)")


def runtime_version() -> str:
    """The installed version of ONNX Runtime, whichever of its distributions it is."""
    for name in RUNTIME_DISTRIBUTIONS:
        try:
            return distributions.version(name)
        except distributions.PackageNotFoundError:
            continue
    return str(load("onnxruntime").__version__)


# --- Samples -------------------------------------------------------------------------------------------------------


def _samples(request: Mapping[str, Any], precisions: LayerPrecisions, params: Mapping[str, Any]) -> list[Any]:
    """The calibration samples used: ``calibration_samples`` of the request's, or none for a cast."""
    given = request.get("samples") or []
    if precisions.calibrated != bool(given):
        raise invalid(f"{precisions.lowest} needs calibration samples (samples)" if precisions.calibrated else
                      "FP16 is not calibrated: give samples only with INT8 or FP8 layers")
    return picked(given, params["calibration_samples"], params.get("seed"))


def _samples_digest(samples: Sequence[Mapping[str, Any]]) -> str:
    """The digest that names the calibration samples in ``export.json``: of each one's id and tensor digests."""
    named = [{"id": sample["id"], "inputs": {name: tensor["sha256"] for name, tensor in sample["inputs"].items()}}
             for sample in samples]
    return hashlib.sha256(canonical_json(named).encode()).hexdigest()


def _feeds(samples: Sequence[Mapping[str, Any]], graphs: Sequence[Graph], artifacts: Any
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
        files = {name: _staged(artifacts, tensor, f"sample {sample['id']}: input {name}")
                 for name, tensor in sample["inputs"].items()}
        for graph in graphs:
            batches = {_batch(files[tensor.name], tensor, sample["id"]) for tensor in graph.inputs}
            if len(batches) > 1:
                raise invalid(f"sample {sample['id']}: its inputs have different batches {sorted(batches)}")
            feeds[graph.name].append({tensor.name: files[tensor.name] for tensor in graph.inputs})
    return feeds


def _staged(artifacts: Any, reference: Mapping[str, str], what: str) -> Path:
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


def _check_interface(model: Any, graph: Graph) -> None:
    """The changed graph still has the inputs and outputs ``export.json`` lists, with their element types."""
    names = load("onnx.helper:tensor_dtype_to_np_dtype")
    actual = [(value.name, str(names(value.type.tensor_type.elem_type)))
              for value in (*model.graph.input, *model.graph.output)]
    expected = [(tensor.name, str(tensor.dtype)) for tensor in (*graph.inputs, *graph.outputs)]
    if actual != expected:
        raise KhaiError(ErrorCode.OP_FAILED.value,
                        f"graph {graph.name}: quantizing changed its inputs or outputs from {expected} to {actual}")


def _combined(staged: StagedExport, record: Mapping[str, Any]) -> dict[str, Any]:
    """The ``quantization`` of the new ``export.json``: ``record``; an INT8 or FP8 export whose other layers were cast
    keeps the record of its quantized layers, by their names, with the precisions of the others.
    """
    previous = staged.metadata.quantization
    if previous is None:
        return dict(Quantization.check(record, "quantization"))
    onnx = load("onnx")
    names = [name for graph in staged.metadata.graphs for name in onnx_graphs.quantized_names(
        onnx.load(str(staged.graph_file(graph)), load_external_data=False))]
    quantized = [{"match": [escape(name) for name in names], "precision": previous.precision}] if names else []
    return dict(Quantization.check({**previous.to_json(), "default_precision": record["default_precision"],
                                    "layers": [*record["layers"], *quantized]}, "quantization"))


def _store(staged: StagedExport, exported: Mapping[str, Any], changed: Mapping[str, tuple[Path, list[Path]]],
           artifacts: Any, updates: Mapping[str, Any]) -> dict[str, Any]:
    """The new ``Exported``: ``export.json`` with ``updates``, the ``changed`` graphs (file, external data) and the
    files that did not change.
    """
    document = staged.metadata.to_json()
    unchanged = {reference["sha256"]: reference for reference in exported["files"]}
    files = []
    for graph in document["graphs"]:
        entries = [graph["file"], *graph.get("external_data", [])]
        if graph["name"] not in changed:
            files += [unchanged[entry["sha256"]] for entry in entries]
            continue
        path, external = changed[graph["name"]]
        folder = Path(graph["file"]["path"]).parent
        graph["file"] = _entry(path, graph["file"]["path"])
        graph["external_data"] = [_entry(item, (folder / item.name).as_posix()) for item in external]
        files.append(artifacts.put_file(path, ArtifactSchema.ONNX_MODEL))
        files += [artifacts.put_file(item, ArtifactSchema.ONNX_DATA) for item in external]
    files += [unchanged[entry["sha256"]] for entry in document.get("sidecars", [])]
    libraries = {**document["producer"].get("libraries", {}), **_libraries()}
    document.update(updates, producer={**document["producer"], "libraries": libraries})
    document = ExportMetadata.check(document, "export metadata")
    return {"schema_version": 1, "metadata": artifacts.put_json(document, ArtifactSchema.EXPORT_METADATA),
            "files": files, "provenance": {**exported.get("provenance", {}), "checkpoint": staged.checkpoint}}


def _entry(path: Path, relative: str) -> dict[str, Any]:
    return dict(FileEntry.check({"path": relative, "sha256": file_sha256(path), "size_bytes": path.stat().st_size}))


def _libraries() -> dict[str, str]:
    """The installed versions of the libraries that changed the graphs."""
    versions = {ONNXRUNTIME: runtime_version()}
    for name in PRODUCER_LIBRARIES:
        try:
            versions[name] = distributions.version(name)
        except distributions.PackageNotFoundError:
            continue
    return versions


__all__ = ["quantize_export"]
