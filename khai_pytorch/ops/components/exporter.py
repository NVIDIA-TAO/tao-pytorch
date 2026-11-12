# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Exporter: a trained model -> deployable ONNX graphs, their metadata and a model's own sidecar files.

The base owns the export path every model shares: the export device and a float32 eval copy of the model, the
output-directory rules (``export.onnx_file`` stays inside the operation output; nothing is overwritten),
``torch.onnx.export`` per graph (the experiment's opset; a dynamic batch dimension when ``export.batch_size`` is -1),
``onnx.checker`` on every graph, an atomic move of all files out of a temporary directory and ``export.json``
(schema ``khai.export.v1``: the files, their inputs/outputs and dynamic axes, the opset). Subclasses implement:

- ``specs(model, target) -> [ExportSpec]``  the graphs to export (module, example inputs, names, file name)

and may override ``prepare(model)`` (e.g. merge adapters) and ``sidecars(model, directory, target)`` (e.g. a
processor or tokenizer beside the graph).

Settings come from the experiment's ``export`` section (``khai_pytorch.config.common.common_config.ExportConfig``);
without one the defaults below apply.
"""
from collections.abc import Sequence
from copy import deepcopy
from dataclasses import dataclass, field
import json
from pathlib import Path
import shutil
import tempfile
from typing import Any

from khai.core.cv.loading import load
from khai.core.cv.schema.packs import OutputFile
from khai.op.components.base import Component, UnsupportedOperation
from khai.op.progress import Update

EXPORT_SCHEMA = "khai.export.v1"
EXPORT_METADATA = OutputFile.EXPORT_METADATA.value
DEFAULTS = {"onnx_file": None, "on_cpu": False, "gpu_id": 0, "opset_version": 17, "batch_size": -1, "verbose": False}
BATCH_AXIS = {0: "batch"}


@dataclass(frozen=True)
class ExportSpec:
    """One graph: the module to trace, its example inputs, input/output names, its file name inside the output and
    the outputs without a batch dimension (``static_outputs``).
    """

    module: Any
    inputs: tuple
    input_names: Sequence[str]
    output_names: Sequence[str]
    filename: str
    static_outputs: Sequence[str] = field(default_factory=tuple)

    def dynamic_axes(self) -> dict[str, dict[int, str]]:
        """A dynamic batch dimension on every input and every output with one."""
        return {name: BATCH_AXIS for name in [*self.input_names, *self.output_names] if name not in self.static_outputs}


class Exporter(Component):
    """A model's ONNX export; subclasses implement ``specs``."""

    def options(self) -> dict[str, Any]:
        """The experiment's ``export`` section over ``DEFAULTS``."""
        return {**DEFAULTS, **(self.config.get("export") or {})}

    def device(self) -> Any:
        """Where the graphs are traced: the CPU (``export.on_cpu``) or ``cuda:<export.gpu_id>``."""
        options = self.options()
        return load("torch").device("cpu" if options["on_cpu"] else f"cuda:{options['gpu_id']}")

    def prepare(self, model: Any) -> Any:
        """The module to trace: a float32 eval copy of the model on the export device."""
        return deepcopy(model).to(self.device(), load("torch").float32).eval()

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
        options = self.options()
        torch, onnx = load("torch"), load("onnx")
        output = Path(output).resolve()
        output.mkdir(parents=True, exist_ok=True)
        target = self.target(output)
        model = self.prepare(self.model)
        specs = self.specs(model, target)
        dynamic = options["batch_size"] == -1
        fastpath = torch.backends.mha.get_fastpath_enabled()
        graphs = []
        try:
            torch.backends.mha.set_fastpath_enabled(False)   # the fused attention kernel does not trace
            with tempfile.TemporaryDirectory(prefix=".onnx-", dir=output) as name:
                directory = Path(name)
                for spec in specs:
                    self.progress.tick(_export_update(spec.filename))
                    path = directory / spec.filename
                    with torch.no_grad():
                        torch.onnx.export(spec.module, spec.inputs, path, input_names=list(spec.input_names),
                                          output_names=list(spec.output_names),
                                          dynamic_axes=spec.dynamic_axes() if dynamic else None,
                                          opset_version=options["opset_version"], dynamo=False, verbose=options["verbose"])
                    onnx.checker.check_model(str(path))
                    graphs.append({"path": spec.filename, "inputs": list(spec.input_names), "outputs": list(spec.output_names),
                                   "dynamic_axes": spec.dynamic_axes() if dynamic else {}})
                self.sidecars(model, directory, target)
                metadata = {"schema": EXPORT_SCHEMA, "model": self.model_id, "format": "onnx",
                            "opset_version": options["opset_version"], "batch_size": options["batch_size"],
                            "graphs": [{**graph, "path": (target.parent / graph["path"]).relative_to(output).as_posix()}
                                       for graph in graphs]}
                (directory / EXPORT_METADATA).write_text(json.dumps(metadata, indent=2, allow_nan=False))
                placed = {item: (output if item.name == EXPORT_METADATA else target.parent) / item.name
                          for item in directory.iterdir()}
                existing = [str(path) for path in placed.values() if path.exists()]
                if existing:
                    raise FileExistsError(f"Export output already exists ({', '.join(existing)}); choose a new output directory")
                target.parent.mkdir(parents=True, exist_ok=True)
                for source, destination in placed.items():
                    shutil.move(str(source), destination)
        finally:
            torch.backends.mha.set_fastpath_enabled(fastpath)
        return [target.parent / graph["path"].rsplit("/", 1)[-1] for graph in graphs]


def _export_update(filename: str) -> Any:
    """The progress update of exporting ``filename``."""
    return Update("export", message=f"Exporting {filename}")


__all__ = ["EXPORT_METADATA", "EXPORT_SCHEMA", "ExportSpec", "Exporter"]
