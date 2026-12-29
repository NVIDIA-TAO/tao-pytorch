# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Exporter: a trained (or quantized) model -> deployable ONNX graphs and ``export.json``.

The base owns the export path every model shares: the export device and an eval copy of the model (float32; an
FP16 checkpoint keeps the dtype of each layer), the output-directory rules (``export.onnx_file`` stays inside the
operation output; nothing is overwritten), ``torch.onnx.export`` per graph (the experiment's opset; a dynamic batch
dimension when ``export.batch_size`` is -1; a model too large for one protobuf gets one ``<graph>.data`` external-data file),
``onnx.checker`` on every graph, an atomic move of all files out of a temporary directory and ``export.json``.

``export.json`` is tao-core's ``khai.export.v1`` (``khai.core.cv.schema.export.ExportMetadata``), checked before it is
written: each graph's typed inputs and outputs (dtype and shape from tracing), file digests, external data, the
preprocessing of its inputs and the embedding spaces of its outputs (from the ``ExportSpec``), the sidecar files, the
checkpoint's digest, the quantization of a quantized checkpoint (``ModelPack.quantization``) and the producer's
versions. A quantized model exports its quantizers as QuantizeLinear / DequantizeLinear nodes; the other layers of an
INT8 or FP8 checkpoint are cast to FP16 in the graph (unless its ``default_precision`` is fp32), whose inputs and
outputs stay as traced.

Subclasses implement:

- ``specs(model, target) -> [ExportSpec]``  the graphs to export (module, example inputs, names, file name, graph
  name, tensor roles, preprocessing, embeddings)

and may override ``prepare(model)`` (e.g. merge adapters) and ``sidecars(model, directory, target)`` (e.g. a
processor or tokenizer beside the graph).

Settings come from the experiment's ``export`` section (``khai_pytorch.config.common.common_config.ExportConfig``);
without one the defaults below apply.
"""
from collections.abc import Iterable, Mapping, Sequence
from contextlib import nullcontext
from copy import deepcopy
from dataclasses import dataclass, field
import hashlib
from importlib import metadata as distributions
import json
from pathlib import Path
import shutil
import tempfile
from typing import Any

from khai.core.cv.loading import load, optional_module
from khai.core.cv.schema.export import EXPORT_FORMAT, EXPORT_SCHEMA, MIN_OPSET, ExportMetadata, ImageInput, TensorRole
from khai.core.cv.schema.packs import OutputFile
from khai.core.cv.validation import READ_CHUNK_BYTES
from khai.core.cv.vocab import ErrorCode, Precision, QuantizedPrecision
from khai.core.errors import CapabilityError
from khai.op.components.base import Component, UnsupportedOperation
from khai.op.progress import Update
from khai_pytorch.ops import onnx_graphs
from khai_pytorch.ops.layer_precisions import LayerPrecisions
from khai_pytorch.ops.quantization import standard_fp8_nodes

EXPORT_METADATA = OutputFile.EXPORT_METADATA.value
DEFAULTS = {"onnx_file": None, "on_cpu": False, "gpu_id": 0, "opset_version": 17, "batch_size": -1, "verbose": False,
            "image_input": ImageInput.FLOAT32.value}
BATCH_DIMENSION = "batch"
BATCH_AXIS = {0: BATCH_DIMENSION}
PRODUCER = "khai-pytorch"
EXTERNAL_DATA_SUFFIX = onnx_graphs.EXTERNAL_DATA_SUFFIX
LIBRARIES = ("torch", "onnx", "nvidia-modelopt")
UNKNOWN_VERSION = "unknown"
TEXT_PREPROCESS = "text"


@dataclass(frozen=True)
class ExportSpec:
    """One graph: the module to trace, its example inputs, input/output names, its file name inside the output and
    the outputs without a batch dimension (``static_outputs``); for ``export.json``: the graph's ``name``, what each
    tensor carries (``roles``: tensor name -> ``TensorRole``; others are ``other``), the ``preprocess`` steps of its
    inputs (a text step's ``tokenizer`` relative to the graph file's directory) and its ``embeddings`` (``id``,
    ``output``, ``normalized``, ``similarity``; the dimension is read from the traced output).
    """

    module: Any
    inputs: tuple
    input_names: Sequence[str]
    output_names: Sequence[str]
    filename: str
    static_outputs: Sequence[str] = field(default_factory=tuple)
    name: str = "model"
    roles: Mapping[str, str] = field(default_factory=dict)
    preprocess: Sequence[Mapping[str, Any]] = field(default_factory=tuple)
    embeddings: Sequence[Mapping[str, Any]] = field(default_factory=tuple)

    def dynamic_axes(self) -> dict[str, dict[int, str]]:
        """A dynamic batch dimension on every input and every output with one."""
        return {name: BATCH_AXIS for name in [*self.input_names, *self.output_names] if name not in self.static_outputs}


@dataclass(frozen=True)
class Placement:
    """Where the export's files go: the operation ``output`` (``export.json``) and the graph ``target`` in it."""

    output: Path
    target: Path

    def relative(self, name: str) -> str:
        """The path of ``name`` (a file placed beside the graphs) relative to the output, as POSIX."""
        return (self.target.parent / name).relative_to(self.output).as_posix()


class Exporter(Component):
    """A model's ONNX export; subclasses implement ``specs``."""

    def options(self) -> dict[str, Any]:
        """The experiment's ``export`` section over ``DEFAULTS``."""
        return {**DEFAULTS, **(self.config.get("export") or {})}

    def device(self) -> Any:
        """Where the graphs are traced: the CPU (``export.on_cpu``) or ``cuda:<export.gpu_id>``."""
        options = self.options()
        return load("torch").device("cpu" if options["on_cpu"] else f"cuda:{options['gpu_id']}")

    def dtype(self) -> Any:
        """The traced weights' dtype: float32, or None for an FP16 checkpoint, whose layers keep the one they have."""
        quantization = self.pack.quantization or {}
        return None if quantization.get("precision") == QuantizedPrecision.FP16 else load("torch").float32

    def casts_graphs(self) -> bool:
        """Whether the graphs' layers without Q/DQ nodes are cast to FP16. KHAI 0.2 and earlier recorded no
        ``default_precision`` and left them in FP32.
        """
        quantization = self.pack.quantization or {}
        return bool(quantization.get("explicit") and quantization.get("default_precision")
                    and LayerPrecisions.recorded(quantization).rest == Precision.FP16)

    def opset(self) -> int:
        """The opset the graphs are traced with: ``export.opset_version``, or the first one that has the Q/DQ nodes the
        graphs need (FP8 ones, or ones with FP16 scales).
        """
        configured = self.options()["opset_version"]
        needed = MIN_OPSET.get((self.pack.quantization or {}).get("precision"), configured)
        return max(configured, needed, onnx_graphs.HALF_QDQ_OPSET if self.casts_graphs() else configured)

    def prepare(self, model: Any) -> Any:
        """The module to trace: an eval copy of the model on the export device in the export dtype (``dtype``)."""
        return deepcopy(model).to(self.device(), self.dtype()).eval()

    def check_quantized_export(self) -> None:
        """A ModelOpt-quantized model (explicit Q/DQ) traced on CUDA runs ModelOpt's CUDA extension; without it the
        traced quantize op raises inside the TorchScript tracer and torch then crashes the process (a segfault, no
        result). ``CapabilityError`` (``not_available``) before that: export on the CPU (``export.on_cpu``), or where
        ModelOpt can build its extension (a CUDA toolkit and ninja, as in the NGC PyTorch image).
        """
        if not (self.pack.quantization or {}).get("explicit") or self.device().type != "cuda":
            return
        extensions = optional_module("modelopt.torch.quantization.extensions")
        if extensions is not None and extensions.get_cuda_ext() is not None:
            return
        raise CapabilityError(
            ErrorCode.NOT_AVAILABLE.value,
            "Exporting a ModelOpt-quantized model on CUDA needs ModelOpt's CUDA extension, which is not available "
            "here (it builds with a CUDA toolkit and ninja); set export.on_cpu: true or run where it builds")

    def specs(self, model: Any, target: Path) -> list[ExportSpec]:
        """The graphs to export from ``model`` (``prepare``'s); ``target`` is the configured graph file."""
        raise UnsupportedOperation(f"{self.model_id} does not implement Exporter.specs")

    def sidecars(self, model: Any, directory: Path, target: Path) -> None:
        """Write the model's extra deployment files into ``directory`` (moved beside the graphs)."""

    def target(self, output: Path) -> Path:
        """The graph file: ``export.onnx_file`` (relative ones inside ``output``), else ``output/model.onnx``; raises
        ValueError when it leaves ``output``.
        """
        configured = self.options()["onnx_file"]
        target = Path(configured) if configured else output / OutputFile.ONNX.value
        target = (target if target.is_absolute() else output / target).resolve()
        if not target.is_relative_to(output):
            raise ValueError("export.onnx_file must remain inside the operation output")
        return target

    def export(self, output: str | Path) -> list[Path]:
        """Export into ``output``; return the graph files (``export.json`` lists them). Raises FileExistsError when a
        file it would write exists (nothing is written then).
        """
        torch = load("torch")
        output = Path(output).resolve()
        output.mkdir(parents=True, exist_ok=True)
        placement = Placement(output, self.target(output))
        self.check_quantized_export()
        model = self.prepare(self.model)
        specs = self.specs(model, placement.target)
        fastpath = torch.backends.mha.get_fastpath_enabled()
        try:
            torch.backends.mha.set_fastpath_enabled(False)   # the fused attention kernel does not trace
            with tempfile.TemporaryDirectory(prefix=".onnx-", dir=output) as name:
                directory = Path(name)
                graphs = [self._export_graph(spec, directory, placement) for spec in specs]
                exported = {entry["path"] for graph in graphs for entry in (graph["file"], *graph["external_data"])}
                self.sidecars(model, directory, placement.target)
                document = self._metadata(graphs, _sidecar_entries(directory, placement, exported))
                (directory / EXPORT_METADATA).write_text(json.dumps(document, indent=2, allow_nan=False))
                _place(directory, placement)
        finally:
            torch.backends.mha.set_fastpath_enabled(fastpath)
        return [placement.target.parent / spec.filename for spec in specs]

    def _export_graph(self, spec: ExportSpec, directory: Path, placement: Placement) -> dict[str, Any]:
        """Trace ``spec`` into ``directory``, check it and describe it as an ``export.json`` graph."""
        torch, onnx = load("torch"), load("onnx")
        options = self.options()
        dynamic = options["batch_size"] == -1
        self.progress.tick(_export_update(spec.filename))
        path = directory / spec.filename
        before = set(directory.iterdir())
        fp8 = (self.pack.quantization or {}).get("precision") == QuantizedPrecision.FP8
        with torch.no_grad(), standard_fp8_nodes() if fp8 else nullcontext():
            # a str path: torch writes a graph over the 2 GiB protobuf limit as external data only to a file name
            torch.onnx.export(spec.module, spec.inputs, str(path), input_names=list(spec.input_names),
                              output_names=list(spec.output_names), dynamic_axes=spec.dynamic_axes() if dynamic else None,
                              opset_version=self.opset(), dynamo=False, verbose=options["verbose"])
            outputs = spec.module(*spec.inputs)
        external = _single_external_data(path, set(directory.iterdir()) - before - {path})
        if self.casts_graphs():
            external = onnx_graphs.save(onnx_graphs.cast_fp16(onnx.load(str(path)), directory), path)
        onnx.checker.check_model(str(path))
        outputs = outputs if isinstance(outputs, (tuple, list)) else (outputs,)
        axes = spec.dynamic_axes() if dynamic else {}
        tensors = _Tensors(spec.roles, axes)
        graph_outputs = tensors.describe(spec.output_names, outputs)
        return {"name": spec.name, "file": _file_entry(path, placement.relative(spec.filename)),
                "external_data": [_file_entry(item, placement.relative(item.name)) for item in external],
                "inputs": tensors.describe(spec.input_names, spec.inputs), "outputs": graph_outputs,
                "preprocess": [_placed_preprocess(step, placement) for step in spec.preprocess],
                "embeddings": [_embedding(space, graph_outputs) for space in spec.embeddings]}

    def _metadata(self, graphs: list[dict[str, Any]], sidecars: list[dict[str, Any]]) -> dict[str, Any]:
        """``export.json`` for ``graphs`` and ``sidecars``, checked against ``ExportMetadata``."""
        options = self.options()
        source = _sha256(Path(self.pack.checkpoint))
        quantization = self.pack.quantization
        document = {"schema": EXPORT_SCHEMA, "model": self.model_id, "format": EXPORT_FORMAT,
                    "opset_version": self.opset(), "batch_size": options["batch_size"], "source": source,
                    "producer": {"package": PRODUCER, "version": _version(PRODUCER), "libraries": _libraries()},
                    "graphs": graphs, "sidecars": sidecars,
                    "quantization": {**quantization, "checkpoint": source} if quantization else None,
                    "validation": {"onnx_checker": True}}
        return dict(ExportMetadata.check(document, "export metadata"))


@dataclass(frozen=True)
class _Tensors:
    """Describes traced tensors for ``export.json``: their roles and the dynamic axes of the export."""

    roles: Mapping[str, str]
    axes: Mapping[str, Mapping[int, str]]

    def describe(self, names: Sequence[str], values: Iterable[Any]) -> list[dict[str, Any]]:
        """``{name, dtype, shape, role}`` of each traced tensor (a dynamic axis by its name)."""
        described = []
        for name, value in zip(names, values, strict=True):
            dynamic = self.axes.get(name, {})
            shape = [dynamic.get(axis, size) for axis, size in enumerate(value.shape)]
            described.append({"name": name, "dtype": str(value.dtype).removeprefix("torch."), "shape": shape,
                              "role": self.roles.get(name, TensorRole.OTHER.value)})
        return described


def _embedding(space: Mapping[str, Any], outputs: list[dict[str, Any]]) -> dict[str, Any]:
    """An embedding space of the spec with its dimension (the traced output's last axis)."""
    shape = next(tensor["shape"] for tensor in outputs if tensor["name"] == space["output"])
    return {**space, "dim": shape[-1]}


def _placed_preprocess(step: Mapping[str, Any], placement: Placement) -> dict[str, Any]:
    """A preprocessing step with its tokenizer path relative to the output (specs give it beside the graphs)."""
    if step["kind"] != TEXT_PREPROCESS:
        return dict(step)
    return {**step, "tokenizer": placement.relative(step["tokenizer"])}


def _sidecar_entries(directory: Path, placement: Placement, exported: set[str]) -> list[dict[str, Any]]:
    """The file entries of every file in ``directory`` that is not an ``exported`` graph or its external data."""
    entries = []
    for path in sorted(directory.rglob("*")):
        relative = placement.relative(path.relative_to(directory).as_posix())
        if path.is_file() and relative not in exported:
            entries.append(_file_entry(path, relative))
    return entries


def _single_external_data(path: Path, created: set[Path]) -> list[Path]:
    """The graph's external data in one ``<graph>.data`` file: the tensor files ``torch.onnx.export`` wrote beside a
    large graph (``created``) are merged into it and removed; [] when there are none.
    """
    if not created:
        return []
    onnx = load("onnx")
    graph = onnx.load(str(path), load_external_data=True)
    for item in created:
        item.unlink()
    location = path.name + EXTERNAL_DATA_SUFFIX
    onnx.save_model(graph, str(path), save_as_external_data=True, all_tensors_to_one_file=True, location=location)
    return [path.parent / location]


def _place(directory: Path, placement: Placement) -> None:
    """Move every file of ``directory`` to its place (``export.json`` into the output, the rest beside the graphs);
    FileExistsError naming the existing destinations, before anything moves.
    """
    placed = {item: (placement.output if item.name == EXPORT_METADATA else placement.target.parent) / item.name
              for item in directory.iterdir()}
    existing = [str(path) for path in placed.values() if path.exists()]
    if existing:
        raise FileExistsError(f"Export output already exists ({', '.join(existing)}); choose a new output directory")
    placement.target.parent.mkdir(parents=True, exist_ok=True)
    for source, destination in placed.items():
        shutil.move(str(source), destination)


def _file_entry(path: Path, relative: str) -> dict[str, Any]:
    """``{path, sha256, size_bytes}`` of an exported file at its ``relative`` place."""
    return {"path": relative, "sha256": _sha256(path), "size_bytes": path.stat().st_size}


def _sha256(path: Path) -> str:
    """The hex sha256 of a file's bytes."""
    checksum = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(READ_CHUNK_BYTES), b""):
            checksum.update(chunk)
    return checksum.hexdigest()


def _version(distribution: str) -> str:
    """An installed distribution's version, or ``UNKNOWN_VERSION``."""
    try:
        return distributions.version(distribution)
    except distributions.PackageNotFoundError:
        return UNKNOWN_VERSION


def _libraries() -> dict[str, str]:
    """The installed versions of the libraries that shape the graphs (``LIBRARIES``)."""
    versions = {name: _version(name) for name in LIBRARIES}
    return {name: version for name, version in versions.items() if version != UNKNOWN_VERSION}


def _export_update(filename: str) -> Any:
    """The progress update of exporting ``filename``."""
    return Update("export", message=f"Exporting {filename}")


__all__ = ["EXPORT_METADATA", "EXPORT_SCHEMA", "ExportSpec", "Exporter"]
