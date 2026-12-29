# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""``quantize.ptq`` on the ONNX graphs of an export, as a Job and as ``khai-op quantize``."""
import json
from pathlib import Path

from khai.core.cv.defaults import method_params
from khai.core.cv.schema.components import Quantized
from khai.core.cv.schema.export import parse_export_metadata
from khai.core.cv.validation import file_sha256
from khai.core.cv.vocab import Module
from khai.core.errors import CapabilityError, KhaiError, ValidationError
from khai.op import cli
from khai.op.commands import staged_export, staged_samples
from khai.op.jobs import JobArtifacts, JobContext
import numpy as np
import onnx
from onnx import TensorProto, helper, numpy_helper
import onnxruntime
import pytest

from khai_pytorch.ops import onnx_graphs
from khai_pytorch.ops.layer_precisions import LayerPrecisions
from khai_pytorch.ops.methods.quantize import Ptq, onnx_qdq

pytest.importorskip("modelopt.onnx.quantization")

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
        self.runs += 1
        workspace = self.root / f"work{self.runs}"
        workspace.mkdir()
        return Quantized.check(method.run(request, JobContext(self.artifacts, workspace)))

    def metadata(self, result):
        return parse_export_metadata(self.artifacts.read_json(result["exported"]["metadata"]))

    def graph(self, result, index=0):
        return onnx.load(str(self.artifacts.path({"sha256": self.metadata(result).graphs[index].file.sha256,
                                                  "uri": "", "schema": "model-onnx"})))


@pytest.fixture
def bench(tmp_path):
    return Workbench(tmp_path)


def ptq(precision="fp16", layers=(), **params):
    """The method with ``layers`` given as (precision, pattern, ...) entries."""
    layers = [{"match": list(match), "precision": name} for name, *match in layers]
    return Ptq({**method_params(Module.QUANTIZE, "ptq"), "precision": precision, "layers": layers, **params})


def int8(*match, **params):
    """INT8 for the nodes that match, FP16 for the others."""
    return ptq(layers=[("int8", *match)], **params)


def types(model):
    """The element type of every weight, by name."""
    return {tensor.name: tensor.data_type for tensor in model.graph.initializer}


def predict(model, image):
    options = onnxruntime.SessionOptions()
    options.graph_optimization_level = onnxruntime.GraphOptimizationLevel.ORT_DISABLE_ALL
    session = onnxruntime.InferenceSession(model.SerializeToString(), options, providers=["CPUExecutionProvider"])
    return session.run(None, {"image": image})[0]


def test_int8_quantizes_the_named_nodes_and_runs_the_others_in_fp16(bench):
    result = bench.run(int8("/features/*", DECONV), bench.request())
    nodes = {node["node"]: node for node in result["nodes"]}
    assert set(nodes) == {CONV, DECONV}                                   # the Relu it also matches has no weights
    assert nodes[CONV]["activations"]["image"] == pytest.approx(max(PEAKS), rel=1e-4)    # of every sample, not the last
    assert nodes[CONV]["weight_axis"] == 0 and nodes[DECONV]["weight_axis"] == 1
    assert result["layers"] == [{"match": ["/features/*", DECONV], "precision": "int8"}]
    assert result["precision"] == "int8" and result["default_precision"] == "fp16"
    assert result["calibration"]["samples"] == len(PEAKS)

    metadata, model = bench.metadata(result), bench.graph(result)
    record = metadata.quantization
    assert (record.precision, record.default_precision, record.export) == (
        "int8", "fp16", file_sha256(bench.export / "export.json"))
    assert metadata.source == "a" * 64 and metadata.opset_version == onnx_graphs.opset(model) >= 19
    assert model.graph.input[0].type.tensor_type.elem_type == TensorProto.FLOAT
    assert types(model)["w2"] == TensorProto.FLOAT16
    image = np.load(bench.samples / "s1/image.npy")
    expected = predict(onnx.load(str(bench.export / "depth.onnx")), image)
    assert np.corrcoef(predict(model, image).ravel(), expected.ravel())[0, 1] > 0.98


def test_the_source_the_other_graph_and_the_sidecar_stay_the_files_they_were(bench):
    source = file_sha256(bench.export / "depth.onnx")
    result = bench.run(ptq("int8"), bench.request())
    assert file_sha256(bench.export / "depth.onnx") == source             # ModelOpt writes over the file it reads
    before = parse_export_metadata(json.loads((bench.export / "export.json").read_text()))
    after = bench.metadata(result)
    assert after.graphs[1] == before.graphs[1] and after.sidecars == before.sidecars
    assert after.graphs[0].file.path == "depth.onnx" and after.graphs[0].file.sha256 != before.graphs[0].file.sha256
    listed = [entry.sha256 for graph in after.graphs for entry in (graph.file, *graph.external_data)]
    assert [file["sha256"] for file in result["exported"]["files"]] == [*listed, after.sidecars[0].sha256]
    assert {node["graph"] for node in result["nodes"]} == {"depth"}


def test_each_layer_runs_at_its_own_precision(bench):
    whole = bench.graph(bench.run(ptq("fp32", [("int8", CONV)]), bench.request()))
    assert TensorProto.FLOAT16 not in types(whole).values()
    result = bench.run(ptq(layers=[("int8", CONV), ("fp32", "/head/*")]), bench.request())
    some = bench.graph(result)
    assert types(some)["w2"] == TensorProto.FLOAT and types(some)["w1"] == TensorProto.FLOAT16
    halves = bench.graph(bench.run(ptq("fp32", [("int8", CONV), ("fp16", "/head/*")]), bench.request()))
    assert types(halves)["w2"] == TensorProto.FLOAT16 and types(halves)["w1"] == TensorProto.FLOAT


def test_the_last_entry_that_matches_a_layer_wins(bench):
    result = bench.run(ptq(layers=[("int8", "*Conv*"), ("fp16", "/up/*", LAST), ("int8", LAST)]), bench.request())
    assert {node["node"] for node in result["nodes"]} == {CONV, LAST}
    assert types(bench.graph(result))["w1"] == TensorProto.FLOAT16
    every = bench.run(ptq("int8", [("fp32", "/head/*"), ("fp16", CONV)]), bench.request())
    assert {node["node"] for node in every["nodes"]} == {DECONV}
    model = types(bench.graph(every))
    assert model["w0"] == TensorProto.FLOAT16 and model["w2"] == TensorProto.FLOAT


def test_no_cast_comes_between_a_quantized_node_and_its_qdq_nodes(bench):
    # the FP32 pattern matches the names ModelOpt gives the Q/DQ nodes of the node that is INT8 after all
    model = bench.graph(bench.run(ptq(layers=[("fp32", "*"), ("int8", DECONV)]), bench.request()))
    producers = {output: node for node in model.graph.node for output in node.output}
    deconvolution = next(node for node in model.graph.node if node.name == DECONV)
    for name in deconvolution.input:
        dequantize = producers[name]
        assert dequantize.op_type == "DequantizeLinear"
        assert dequantize.input[0] not in producers or producers[dequantize.input[0]].op_type == "QuantizeLinear"


FP8 = TensorProto.FLOAT8E4M3FN


def test_fp8_quantizes_convolutions_and_runs_the_others_in_fp16(bench):
    model = onnx.load(str(bench.export / "depth.onnx"))
    random = np.random.default_rng(2)
    wide = {"w0": (16, 16, 3, 3), "w1": (16, 24, 2, 2), "w2": (16, 24, 3, 3)}
    for tensor in model.graph.initializer:
        if tensor.name in wide:
            weight = random.normal(size=wide[tensor.name]).astype(np.float32)
            tensor.CopyFrom(numpy_helper.from_array(weight, tensor.name))
    model.graph.input[0].type.tensor_type.shape.dim[1].dim_value = 16
    model.graph.output[0].type.tensor_type.shape.dim[1].dim_value = 16
    metadata = json.loads((bench.export / "export.json").read_text())
    metadata["graphs"][0]["inputs"][0]["shape"] = [1, 16, 8, 8]
    (bench.export / "export.json").write_text(json.dumps(metadata))
    bench.replace(model)
    for sample in bench.samples.iterdir():
        np.save(sample / "image.npy", np.tile(np.load(sample / "image.npy"), (1, 4, 1, 1)))

    result = bench.run(ptq(layers=[("fp8", "*Conv")]), bench.request())
    assert result["precision"] == "fp8" and {node["node"] for node in result["nodes"]} == {CONV, LAST}
    [first] = [node for node in result["nodes"] if node["node"] == CONV]
    assert first["activations"]["image"] == pytest.approx(max(PEAKS), rel=1e-4) and first["weight_axis"] == 0
    half = bench.graph(result)
    zeros = {tensor.data_type for node in half.graph.node if node.op_type == "QuantizeLinear"
             for tensor in half.graph.initializer if tensor.name == node.input[2]}
    assert zeros == {FP8} and types(half)["w1"] == TensorProto.FLOAT16
    image = np.load(bench.samples / "s1/image.npy")
    assert np.corrcoef(predict(half, image).ravel(), predict(model, image).ravel())[0, 1] > 0.98
    every = bench.run(ptq("fp8"), bench.request())
    assert {node["node"] for node in every["nodes"]} == {CONV, LAST}
    with pytest.raises(ValidationError, match=f"does not quantize {DECONV} to fp8.*not a transposed one"):
        bench.run(ptq(layers=[("fp8", CONV, DECONV)]), bench.request())


def test_only_the_graphs_with_a_named_node_are_calibrated(bench):
    model = onnx.load(str(bench.export / "depth.onnx"))
    next(node for node in model.graph.node if node.name == CONV).name = "/only/Conv"
    bench.replace(model)
    result = bench.run(int8("/only/*"), bench.request(graphs=[]))
    assert [node["graph"] for node in result["nodes"]] == ["depth"]
    other = bench.graph(result, 1)
    assert not onnx_graphs.has_qdq(other) and types(other)["w0"] == TensorProto.FLOAT16


def test_a_convolution_modelopt_leaves_out_fails_when_named_and_is_reported_otherwise(bench, caplog):
    model = onnx.load(str(bench.export / "depth.onnx"))
    weight = next(tensor for tensor in model.graph.initializer if tensor.name == "w2")
    weight.CopyFrom(numpy_helper.from_array(np.ones((3, 24, 1, 3), np.float32), "w2"))
    node = next(node for node in model.graph.node if node.name == LAST)
    del node.attribute[:]
    node.attribute.extend(helper.make_attribute(*given) for given in (("kernel_shape", [1, 3]), ("pads", [0, 1, 0, 1])))
    model.graph.output[0].type.tensor_type.shape.dim[1].dim_value = 3
    bench.replace(model)
    with pytest.raises(ValidationError, match=f"does not quantize {LAST} "):
        bench.run(int8(CONV, LAST), bench.request())
    result = bench.run(int8("*Conv"), bench.request())
    assert [node["node"] for node in result["nodes"]] == [CONV] and LAST in caplog.text


def test_calibration_samples_and_seed_pick_the_samples(bench):
    first = bench.run(int8(CONV, calibration_samples=1), bench.request())
    assert first["calibration"]["samples"] == 1
    assert first["nodes"][0]["activations"]["image"] == pytest.approx(PEAKS[0], rel=1e-4)
    entropy = bench.run(int8(CONV, algorithm="entropy"), bench.request())
    assert 0 < entropy["nodes"][0]["activations"]["image"] <= max(PEAKS) * 1.001


def test_fp16_casts_a_graph_and_one_with_int8_layers(bench):
    plain = bench.run(ptq(layers=[("fp32", LAST)]), bench.request(calibrated=False))
    model = bench.graph(plain)
    assert plain["nodes"] == []
    assert types(model)["w0"] == TensorProto.FLOAT16 and types(model)["w2"] == TensorProto.FLOAT
    image = np.load(bench.samples / "s0/image.npy")
    expected = predict(onnx.load(str(bench.export / "depth.onnx")), image)
    np.testing.assert_allclose(predict(model, image), expected, rtol=0.01, atol=0.2)
    assert bench.metadata(plain).quantization.precision == "fp16"

    quantized = bench.run(ptq("fp32", [("int8", "/features/*")]), bench.request())
    half = bench.run(ptq(layers=[("fp32", "/up/*")]), bench.request(quantized["exported"], calibrated=False))
    record = bench.metadata(half).quantization
    assert (record.precision, record.default_precision, record.calibration.samples) == ("int8", "fp16", len(PEAKS))
    precisions = LayerPrecisions.recorded(record.to_json())
    assert [precisions.of_node(name) for name in (CONV, DECONV, LAST)] == ["int8", "fp32", "fp16"]
    assert [node["node"] for node in half["nodes"]] == [CONV]
    assert types(bench.graph(half))["w2"] == TensorProto.FLOAT16 and types(bench.graph(half))["w1"] == TensorProto.FLOAT
    with pytest.raises(ValidationError, match="in FP16 already"):
        bench.run(ptq(), bench.request(half["exported"], calibrated=False))
    with pytest.raises(ValidationError, match="quantized already"):
        bench.run(ptq("int8"), bench.request(quantized["exported"]))


@pytest.mark.parametrize(("method", "calibrated", "message"), [
    (ptq(layers=[("int8", "/typo/*")]), True, "No node of the graphs matches '/typo/\\*'"),
    (ptq(layers=[("fp32", "/typo")]), False, "matches '/typo'"),
    (int8("/features/Relu"), True, "layers leaves no node in int8"),
    (ptq(layers=[("int8", CONV), ("fp16", CONV)]), True, "layers leaves no node in int8"),
    (ptq("int8", algorithm="percentile", percentile=99.9), True, "calibrated with max or entropy, not percentile"),
    (ptq("int8", per_channel_weights=False), True, "a scale per channel"),
    (ptq("int8"), False, "int8 needs calibration samples"),
    (ptq(), True, "FP16 is not calibrated"),
])
def test_options_an_export_does_not_take_fail_with_the_reason(bench, method, calibrated, message):
    with pytest.raises(ValidationError, match=message) as raised:
        bench.run(method, bench.request(calibrated=calibrated))
    assert raised.value.code == "invalid_arguments"


@pytest.mark.parametrize(("name", "value", "message"), [
    ("photo", np.zeros(SHAPE, np.float32), "no image; unknown photo"),
    ("image", np.zeros(SHAPE, np.float64), r"float64\[1, 4, 8, 8\], the graph takes float32"),
    ("image", np.zeros([1, 4, 8, 9], np.float32), r"\[1, 4, 8, 9\]"),
])
def test_samples_that_do_not_fit_the_graph_fail_with_the_reason(bench, name, value, message):
    (bench.samples / "s2/image.npy").unlink()
    np.save(bench.samples / f"s2/{name}.npy", value)
    with pytest.raises(ValidationError, match=message):
        bench.run(ptq("int8"), bench.request())


def test_a_graph_with_plugin_nodes_is_cast_but_not_quantized(bench):
    model = onnx.load(str(bench.export / "depth.onnx"))
    model.graph.node[1].op_type, model.graph.node[1].domain = "FastRelu", "trt.plugins"
    model.opset_import.append(helper.make_opsetid("trt.plugins", 1))
    bench.replace(model)
    with pytest.raises(ValidationError, match="plugin nodes .*/features/Relu"):
        bench.run(ptq("int8"), bench.request())
    result = bench.run(ptq(layers=[("fp32", "/features/Relu")]), bench.request(calibrated=False))
    nodes = {node.name: node for node in bench.graph(result).graph.node}
    assert nodes["/features/Relu"].domain == "trt.plugins" and "/features/Conv" in nodes


def test_a_gpu_calibration_that_would_run_on_the_cpu_fails(bench, monkeypatch):
    monkeypatch.setattr(onnx_qdq, "_runs", lambda enabled: False)
    with pytest.raises(CapabilityError, match="set the device to cpu") as raised:
        bench.run(ptq("int8"), bench.request(config={"device": "cuda"}))
    assert raised.value.code == "not_available"


@pytest.mark.gpu
@pytest.mark.skipif("CUDAExecutionProvider" not in onnxruntime.get_available_providers(),
                    reason="needs onnxruntime-gpu")
def test_a_calibration_on_the_gpu_gives_the_same_ranges(bench):
    try:
        provider = onnx_qdq.providers("cuda:0")
    except CapabilityError as error:
        pytest.skip(str(error))
    assert provider == ["cuda:0", "cpu"]
    result = bench.run(int8(CONV), bench.request(config={"device": "cuda:0"}))
    assert result["nodes"][0]["activations"]["image"] == pytest.approx(max(PEAKS), rel=1e-4)


def test_the_sorted_graph_keeps_its_order_and_puts_appended_nodes_before_their_users():
    nodes = [helper.make_node("Relu", ["late"], ["y"], "user"), helper.make_node("Relu", ["x"], ["z"], "free"),
             helper.make_node("Relu", ["x"], ["late"], "appended")]
    value = [helper.make_tensor_value_info(name, TensorProto.FLOAT, [1]) for name in "xyz"]
    graph = helper.make_graph(nodes, "g", value[:1], value[1:])
    onnx_graphs._sort(graph)
    assert [node.name for node in graph.node] == ["free", "appended", "user"]


def command(*args):
    cli.main(["quantize", *map(str, args)])


def test_the_command_writes_an_export_the_next_command_takes(bench, tmp_path, capsys):
    output = tmp_path / "int8"
    command("--exported", bench.export, "--samples", bench.samples, "--device", "cpu", "--param", "precision=fp16",
            "--param", f'layers=[{{"match": ["{CONV}"], "precision": "int8"}}]', "--output", output)
    printed = json.loads(capsys.readouterr().out)                         # the result only: ModelOpt's log is on stderr
    assert printed == json.loads((output / "quantize.json").read_text())
    assert printed["exported"]["metadata"] == {"path": "export.json", "schema": "model-export-metadata"}
    assert sorted(path.name for path in output.iterdir()) == [
        "depth.onnx", "export.json", "notes.txt", "other.onnx", "quantize.json"]
    assert {node["graph"] for node in printed["nodes"]} == {"depth", "other"}
    for source in (output, output / "export.json"):
        exported, model = staged_export(source, JobArtifacts(tmp_path / "in", tmp_path / "out"))
        assert model == "tiny" and len(exported["files"]) == 3
    with pytest.raises(SystemExit) as raised:
        command("--exported", output, "--samples", bench.samples, "--device", "cpu", "--param", "precision=int8",
                "--output", tmp_path / "again")
    assert raised.value.code == 2 and "quantized already" in capsys.readouterr().err


def test_the_command_does_not_write_over_the_export_it_reads(bench, capsys):
    before = file_sha256(bench.export / "depth.onnx")
    with pytest.raises(SystemExit):
        command("--exported", bench.export, "--output", bench.export)
    assert "choose another folder" in capsys.readouterr().err and file_sha256(bench.export / "depth.onnx") == before


def test_a_calibration_that_skips_samples_is_an_error(bench, monkeypatch):
    def only_the_first(reader):
        reader.read += 1
        return reader.get_first() if reader.read == 1 else None

    monkeypatch.setattr(onnx_qdq.SampleReader, "get_next", only_the_first)
    with pytest.raises(KhaiError, match="read 2 of the 3 samples"):
        bench.run(int8(CONV), bench.request())
