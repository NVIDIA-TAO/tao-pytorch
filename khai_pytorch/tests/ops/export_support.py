# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""A small export for the tests of the ops that change ONNX graphs (``quantize``, ``edit_graph``)."""
import json
from pathlib import Path

from khai.core.cv.schema.components import GraphEdited, Quantized
from khai.core.cv.schema.export import parse_export_metadata
from khai.core.cv.validation import file_sha256
from khai.core.cv.vocab import Module
from khai.op.commands import staged_export, staged_samples
from khai.op.jobs import JobArtifacts, JobContext
import numpy as np
import onnx
from onnx import TensorProto, helper, numpy_helper
import onnxruntime

SHAPE = [1, 4, 8, 8]
PEAKS = (1.0, 9.0, 3.0)   # each sample's largest input value: the calibration's answer is not the last one's
CONV, DECONV, LAST = "/features/Conv", "/up/ConvTranspose", "/head/Conv"


def write_graph(path: Path, opset: int = 17) -> None:
    """``image`` -> Conv -> Relu -> ConvTranspose -> Conv -> ``depth``, plus a ``Min`` FP16 casts leave in FP32."""
    random = np.random.default_rng(0)

    def weight(name, shape):
        return numpy_helper.from_array(random.normal(size=shape).astype(np.float32), name)

    pads = {"kernel_shape": [3, 3], "pads": [1, 1, 1, 1]}
    nodes = [helper.make_node("Conv", ["image", "w0"], ["a"], CONV, **pads),
             helper.make_node("Relu", ["a"], ["b"], "/features/Relu"),
             helper.make_node("ConvTranspose", ["b", "w1"], ["c"], DECONV, kernel_shape=[2, 2], strides=[2, 2]),
             helper.make_node("Conv", ["c", "w2"], ["d"], LAST, **pads),
             helper.make_node("Min", ["d", "limit"], ["depth"], "/head/Min")]
    graph = helper.make_graph(
        nodes, "tiny", [helper.make_tensor_value_info("image", TensorProto.FLOAT, SHAPE)],
        [helper.make_tensor_value_info("depth", TensorProto.FLOAT, [1, 8, 16, 16])],
        [weight("w0", (16, 4, 3, 3)), weight("w1", (16, 24, 2, 2)), weight("w2", (8, 24, 3, 3)),
         numpy_helper.from_array(np.float32(1000), "limit")])
    onnx.save(helper.make_model(graph, opset_imports=[helper.make_opsetid("", opset)], ir_version=8), str(path))


class Workbench:
    """An export of two graphs (``depth`` and a copy, ``other``) with a sidecar, and calibration samples."""

    def __init__(self, root: Path) -> None:
        self.root, self.export, self.samples = root, root / "export", root / "samples"
        self.export.mkdir()
        graphs = []
        for name in ("depth", "other"):
            path = self.export / f"{name}.onnx"
            write_graph(path)
            graphs.append({"name": name, "file": self.entry(path),
                           "inputs": [{"name": "image", "dtype": "float32", "shape": SHAPE, "role": "image"}],
                           "outputs": [{"name": "depth", "dtype": "float32", "shape": [1, 8, 16, 16]}]})
        (self.export / "notes.txt").write_text("a sidecar")
        document = {"schema": "khai.export.v1", "model": "tiny", "format": "onnx", "opset_version": 17, "batch_size": 1,
                    "source": "a" * 64, "producer": {"package": "test", "version": "1", "libraries": {"torch": "2"}},
                    "graphs": graphs, "sidecars": [self.entry(self.export / "notes.txt")], "quantization": None,
                    "validation": {"onnx_checker": True}}
        (self.export / "export.json").write_text(json.dumps(document))
        random = np.random.default_rng(1)
        for index, peak in enumerate(PEAKS):
            folder = self.samples / f"s{index}"
            folder.mkdir(parents=True)
            image = random.uniform(-0.5, 0.5, size=SHAPE).astype(np.float32)
            image[0, 0, 0, 0] = peak
            np.save(folder / "image.npy", image)
        self.artifacts, self.runs = JobArtifacts(root / "inputs", root / "outputs"), 0

    @staticmethod
    def entry(path: Path) -> dict:
        return {"path": path.name, "sha256": file_sha256(path), "size_bytes": path.stat().st_size}

    def replace(self, model) -> None:
        """``model`` in place of the ``depth`` graph."""
        path, metadata = self.export / "depth.onnx", self.export / "export.json"
        onnx.save(model, str(path))
        document = json.loads(metadata.read_text())
        document["graphs"][0].update(file=self.entry(path), outputs=[{
            "name": "depth", "dtype": "float32",
            "shape": [axis.dim_value for axis in model.graph.output[0].type.tensor_type.shape.dim]}])
        metadata.write_text(json.dumps(document))

    def request(self, exported=None, calibrated=True, **changes) -> dict:
        exported = exported or staged_export(self.export, self.artifacts)[0]
        samples = {"samples": staged_samples(self.samples, self.artifacts)} if calibrated else {}
        return {"schema_version": 1, "model": "tiny", "exported": exported,
                "config": {"device": "cpu"}, "graphs": ["depth"], **samples, **changes}

    def run(self, method, request) -> dict:
        """The result of ``method``, checked by the op's contract."""
        self.runs += 1
        workspace = self.root / f"work{self.runs}"
        workspace.mkdir()
        contract = {Module.QUANTIZE: Quantized, Module.EDIT_GRAPH: GraphEdited}[method.module]
        return contract.check(method.run(request, JobContext(self.artifacts, workspace)))

    def metadata(self, result):
        return parse_export_metadata(self.artifacts.read_json(result["exported"]["metadata"]))

    def graph(self, result, index=0):
        return onnx.load(str(self.artifacts.path({"sha256": self.metadata(result).graphs[index].file.sha256,
                                                  "uri": "", "schema": "model-onnx"})))


def predict(model, image):
    """The output of ``model`` on the CPU, graph optimizations off."""
    options = onnxruntime.SessionOptions()
    options.graph_optimization_level = onnxruntime.GraphOptimizationLevel.ORT_DISABLE_ALL
    session = onnxruntime.InferenceSession(model.SerializeToString(), options, providers=["CPUExecutionProvider"])
    return session.run(None, {"image": image})[0]
