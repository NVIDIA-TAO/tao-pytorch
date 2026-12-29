# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""``edit_graph.python``: a script changes the ONNX graphs of an export, as a Job and as ``khai-op edit_graph``."""
import json

from export_support import LAST, Workbench, predict
from khai.core.cv.validation import file_sha256
from khai.core.errors import CapabilityError, KhaiError, ValidationError
from khai.op import cli
from khai.op.commands import staged_export, staged_file, staged_samples
from khai.op.jobs import JobArtifacts
import numpy as np
import onnx
import onnxruntime
import pytest

from khai_pytorch.ops.methods.edit_graph import Python, compare

# Replaces the Relu with a plugin node, appended to the end and with no operator set declared
PLUGIN = """
from onnx import helper

def rewrite(model, name="FastRelu"):
    [relu] = [node for node in model.graph.node if node.op_type == "Relu"]
    model.graph.node.remove(relu)
    model.graph.node.append(helper.make_node(name, relu.input, relu.output, "/features/fast", domain="trt.plugins"))
    print("replaced", relu.name)
"""
# Folds the last weight into a scaled copy and puts the scale after the convolution: the same numbers, nearly
SCALE = """
import numpy as np
from onnx import helper, numpy_helper

def rewrite(model, scale):
    weight = next(tensor for tensor in model.graph.initializer if tensor.name == "w2")
    model.graph.initializer.append(numpy_helper.from_array(numpy_helper.to_array(weight) * np.float32(scale), "w2s"))
    model.graph.initializer.append(numpy_helper.from_array(np.float32(1 / 4), "unscale"))
    last = next(node for node in model.graph.node if node.name == "/head/Conv")
    last.input[1], last.output[0] = "w2s", "scaled"
    model.graph.node.append(helper.make_node("Mul", ["scaled", "unscale"], ["d"], "/head/Mul"))
    return model
"""
HALVE = """
from onnx import helper, TensorProto, numpy_helper
import numpy as np

def rewrite(model):
    graph = model.graph
    graph.initializer.append(numpy_helper.from_array(np.array([1, 1, 2, 2], np.float32), "scales"))
    graph.node.append(helper.make_node("Resize", ["image", "", "scales"], ["large"], "/resize", mode="nearest"))
    next(node for node in graph.node if node.name == "/features/Conv").input[0] = "large"
    for axis in (2, 3):
        graph.input[0].type.tensor_type.shape.dim[axis].dim_value = 4
"""


@pytest.fixture
def bench(tmp_path):
    return Workbench(tmp_path)


def edit(bench, script, compared=False, timeout_s=60, **changes):
    """The result of ``script`` on the ``depth`` graph."""
    path = bench.root / f"script{bench.runs}.py"
    path.write_text(script)
    request = {"schema_version": 1, "model": "tiny", "exported": staged_export(bench.export, bench.artifacts)[0],
               "script": staged_file(path, "graph-edit-script", bench.artifacts), "graphs": ["depth"], **changes}
    if compared:
        request["samples"] = staged_samples(bench.samples, bench.artifacts)
    return bench.run(Python({"timeout_s": timeout_s}), request)


def log(bench, result):
    return bench.artifacts.path(result["log"]).read_text()


def test_a_script_puts_a_plugin_node_into_a_graph(bench):
    result = edit(bench, PLUGIN, arguments={"name": "FasterRelu"})
    [graph] = result["graphs"]
    assert (graph["graph"], graph["nodes_before"], graph["nodes_after"]) == ("depth", 5, 5)
    assert graph["operators"] == {"FasterRelu": 1, "Relu": -1} and result["samples"] == 0
    assert graph["plugin_nodes"] == [{"node": "/features/fast", "op_type": "FasterRelu", "domain": "trt.plugins"}]
    assert "replaced /features/Relu" in log(bench, result)
    model = bench.graph(result)
    assert [node.op_type for node in model.graph.node] == ["Conv", "FasterRelu", "ConvTranspose", "Conv", "Min"]
    assert {entry.domain: entry.version for entry in model.opset_import} == {"": 17, "trt.plugins": 1}


def test_export_json_names_every_script_and_the_export_it_changed(bench):
    first = edit(bench, PLUGIN)
    metadata = bench.metadata(first)
    [record] = metadata.edits
    assert record.export == file_sha256(bench.export / "export.json") and record.graphs == ["depth"]
    assert record.script == first["provenance"]["script"] and record.arguments == {}
    assert metadata.source == "a" * 64 and metadata.graphs[0].file.path == "depth.onnx"
    second = edit(bench, PLUGIN.replace('"Relu"]', '"FastRelu"]'), exported=first["exported"], arguments={"name": "B"})
    assert [entry.arguments for entry in bench.metadata(second).edits] == [{}, {"name": "B"}]
    assert bench.metadata(second).edits[1].export == first["exported"]["metadata"]["sha256"]


def test_the_other_graph_the_sidecar_and_the_source_stay_the_files_they_were(bench):
    before = {path.name: file_sha256(path) for path in bench.export.iterdir()}
    result = edit(bench, PLUGIN)
    assert {path.name: file_sha256(path) for path in bench.export.iterdir()} == before
    metadata = bench.metadata(result)
    assert metadata.graphs[1].file.sha256 == before["other.onnx"] and metadata.sidecars[0].sha256 == before["notes.txt"]
    assert len(result["exported"]["files"]) == 3


def test_the_outputs_are_compared_on_samples_and_unused_weights_go(bench):
    result = edit(bench, SCALE, compared=True, arguments={"scale": 4})
    [difference] = result["graphs"][0]["differences"]
    assert result["samples"] == 3 and difference["output"] == "depth"
    assert difference["max_abs"] < 1e-3 * difference["reference_max_abs"]
    model = bench.graph(result)
    assert {tensor.name for tensor in model.graph.initializer} == {"w0", "w1", "w2s", "unscale", "limit"}
    wrong = edit(bench, SCALE, compared=True, arguments={"scale": 8})["graphs"][0]["differences"][0]
    images = [np.load(bench.samples / f"s{index}/image.npy") for index in range(3)]
    pairs = [[predict(model, image) for model in (onnx.load(str(bench.export / "depth.onnx")), bench.graph(
        edit(bench, SCALE, arguments={"scale": 8})))] for image in images]
    apart = [np.abs(old - new) for old, new in pairs]
    assert wrong["max_abs"] == pytest.approx(max(item.max() for item in apart), rel=1e-5)
    assert wrong["mean_abs"] == pytest.approx(np.mean(apart), rel=1e-5)


def test_nodes_no_output_needs_are_removed_with_their_weights(bench):
    skip = "def rewrite(model):\n    model.graph.node[-2].input[0], model.graph.node[-2].input[1] = 'image', 'w3'\n" \
           "    import numpy, onnx\n    model.graph.initializer.append(onnx.numpy_helper.from_array(" \
           "numpy.ones((8, 4, 3, 3), 'float32'), 'w3'))\n"
    result = edit(bench, skip)
    assert [node.name for node in bench.graph(result).graph.node] == [LAST, "/head/Min"]
    assert result["graphs"][0]["nodes_after"] == 2
    assert {tensor.name for tensor in bench.graph(result).graph.initializer} == {"w3", "limit"}


@pytest.mark.parametrize(("script", "message"), [
    ("def rewrite(model):\n    assert False, 'no such block'\n", r"exit code 1\)(.|\n)*no such block"),
    ("def change(model):\n    pass\n", "no rewrite\\(model\\) function"),
    ("def rewrite(model):\n    return 3\n", "returned a int"),
    ("def rewrite(model):\n    pass\n", "changed nothing"),
    ("def rewrite(model):\n    model.graph.node[1].input[0] = 'nowhere'\n", "not valid ONNX(.|\n)*nowhere"),
    ("def rewrite(model):\n    model.graph.node[0].input[0] = 'd'\n", "has a cycle"),
    ("def rewrite(model):\n    model.graph.output[0].name = 'c'\n", "changed the graph's inputs or outputs.*depth"),
    (HALVE, r"image float32\[1, 4, 8, 8\] -> image float32\[1, 4, 4, 4\]"),
    ("import khai_pytorch.ops.pack.missing\n", "exit code 1"),
])
def test_a_script_that_cannot_be_used_fails_with_the_reason(bench, script, message):
    with pytest.raises(ValidationError, match=message) as raised:
        edit(bench, script)
    assert raised.value.code == "invalid_arguments"


def test_a_new_interface_is_written_to_export_json_when_it_is_asked_for(bench):
    document = json.loads((bench.export / "export.json").read_text())
    document["graphs"][0]["preprocess"] = [{
        "kind": "image", "input": "image", "height": 8, "width": 8, "resize": "bilinear",
        "normalize": {"in_graph": False, "scale": 1.0, "mean": [0.5], "std": [0.5]}}]
    (bench.export / "export.json").write_text(json.dumps(document))
    result = edit(bench, HALVE, new_interface=True)
    [graph, other] = bench.metadata(result).graphs
    assert graph.inputs[0].shape == [1, 4, 4, 4] and graph.inputs[0].role == "image"
    assert (graph.preprocess[0].height, graph.preprocess[0].width) == (4, 4) and other.inputs[0].shape == [1, 4, 8, 8]
    image = np.zeros([1, 4, 4, 4], np.float32)
    assert predict(bench.graph(result), image).shape == (1, 8, 16, 16)
    with pytest.raises(ValidationError, match="not with new_interface"):
        edit(bench, HALVE, compared=True, new_interface=True)


def test_a_graph_with_plugin_nodes_is_not_compared(bench):
    with pytest.raises(ValidationError, match="cannot run plugin nodes .FastRelu.*run_engine"):
        edit(bench, PLUGIN, compared=True)


def test_a_change_that_gives_nan_fails(bench):
    broken = SCALE.replace("np.float32(1 / 4)", "np.float32(np.nan)")
    with pytest.raises(ValidationError, match="depth has NaN"):
        edit(bench, broken, compared=True, arguments={"scale": 4})


def test_a_script_is_stopped_at_the_time_limit_with_the_processes_it_started(bench):
    script = ("import subprocess\ndef rewrite(model):\n    print('started', flush=True)\n"
              "    subprocess.run(['sleep', '60'])\n")
    with pytest.raises(KhaiError, match="stopped after 3 s(.|\n)*started") as raised:
        edit(bench, script, timeout_s=3)
    assert raised.value.code == "op_failed"


def test_a_script_does_not_get_the_jobs_environment(bench, monkeypatch):
    monkeypatch.setenv("KHAI_TEST_TOKEN", "secret")
    show = PLUGIN.replace('print("replaced", relu.name)', "import os; print(sorted(os.environ))")
    printed = log(bench, edit(bench, show))
    assert "'PATH'" in printed and "KHAI_TEST_TOKEN" not in printed


def test_a_comparison_asked_for_a_gpu_does_not_fall_back_to_the_cpu(bench, monkeypatch):
    pytest.importorskip("torch")
    monkeypatch.setattr(onnxruntime, "get_available_providers", lambda: ["CPUExecutionProvider"])
    with pytest.raises(CapabilityError, match="set the device to cpu"):
        edit(bench, SCALE, compared=True, arguments={"scale": 4}, config={"device": "cuda"})


@pytest.mark.gpu
def test_a_comparison_runs_on_the_gpu(bench):
    if compare.CUDA_PROVIDER not in onnxruntime.get_available_providers():
        pytest.skip("needs onnxruntime-gpu")
    try:
        result = edit(bench, SCALE, compared=True, arguments={"scale": 4}, config={"device": "cuda:0"})
    except CapabilityError as error:
        pytest.skip(str(error))
    [difference] = result["graphs"][0]["differences"]
    assert difference["max_abs"] < 1e-3 * difference["reference_max_abs"]


def test_an_export_of_another_model_is_refused(bench):
    with pytest.raises(ValidationError, match="The export is of tiny, the request of other"):
        edit(bench, PLUGIN, model="other")


def command(*args):
    cli.main(["edit_graph", *map(str, args)])


def test_the_command_writes_an_export_the_next_command_takes(bench, tmp_path, capsys):
    script, output = tmp_path / "plugin.py", tmp_path / "edited"
    script.write_text(PLUGIN)
    command("--exported", bench.export, "--script", script, "--argument", "name=A", "--output", output)
    printed = json.loads(capsys.readouterr().out)
    assert printed == json.loads((output / "edit_graph.json").read_text())
    assert sorted(path.name for path in output.iterdir()) == [
        "depth.onnx", "edit.log", "edit_graph.json", "export.json", "notes.txt", "other.onnx"]
    assert [graph["graph"] for graph in printed["graphs"]] == ["depth", "other"]
    assert "uri" not in printed["provenance"]["source"] and "graph other" in (output / "edit.log").read_text()
    for source in (output, output / "export.json"):
        exported, model = staged_export(source, JobArtifacts(tmp_path / "in", tmp_path / "out"))
        assert model == "tiny" and len(exported["files"]) == 3


def test_the_command_takes_samples_and_keeps_the_export_it_reads(bench, tmp_path, capsys):
    script = tmp_path / "scale.py"
    script.write_text(SCALE)
    command("--exported", bench.export, "--script", script, "--argument", "scale=4", "--graphs", "depth",
            "--samples", bench.samples, "--output", tmp_path / "scaled")
    assert json.loads(capsys.readouterr().out)["samples"] == 3
    with pytest.raises(SystemExit) as raised:
        command("--exported", bench.export, "--script", script, "--output", bench.export)
    assert raised.value.code == 2 and "choose another folder" in capsys.readouterr().err
    with pytest.raises(SystemExit):
        command("--exported", bench.export, "--output", tmp_path / "none")
    assert "--exported needs --script" in capsys.readouterr().err
