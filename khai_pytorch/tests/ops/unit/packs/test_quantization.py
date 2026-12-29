# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Model Gear quantization (KHAI-399): quantized checkpoints, the quantize methods as Job methods, and the export of
a quantized model with ``export.json`` (``khai.export.v1``)."""
import json
from pathlib import Path
import zipfile

import onnx
import onnxruntime
from PIL import Image
import pytest
import torch

from khai.core.cv.defaults import method_params
from khai.core.cv.schema.components import Exported, Quantized
from khai.core.cv.schema.export import ExportMetadata, parse_export_metadata
from khai.core.cv.vocab import ArtifactSchema, Module, Operation
from khai.core.errors import CapabilityError, ValidationError
from khai.op import cli
from khai.op.datasets import DatasetKind
from khai.op.jobs.jobs import JobArtifacts, JobContext, bind
from khai_data_services.ops.services import snapshot_dataset
from khai_pytorch.ops import quantization
from khai_pytorch.ops.layer_precisions import LayerPrecisions
from khai_pytorch.ops.methods.packs import open_pack
from khai_pytorch.ops.methods.quantize import Ptq
from khai_pytorch.ops.methods.quantize.calibration import picked
from khai_pytorch.ops.methods.quantize.torch_qdq import calibrate_histogram, disable_uncalibrated, quant_config
from khai_pytorch.ops.operations import ExportOp
from siglip2_support import single_thread, staged_model  # noqa: F401

# ModelOpt is the ``quantize`` extra (not in every ops environment yet): the quantize methods load it when they run.
mtq = pytest.importorskip("modelopt.torch.quantization")
extensions = pytest.importorskip("modelopt.torch.quantization.extensions")

INT8 = {"precision": "int8", "layers": [], "calibration_samples": 4, "algorithm": "max", "per_channel_weights": True}
FP16 = {**INT8, "precision": "fp16"}
FORMAT = "retrieval.identities"


def network():
    torch.manual_seed(0)
    return torch.nn.Sequential(torch.nn.Linear(4, 8), torch.nn.LayerNorm(8), torch.nn.Linear(8, 2))


def entry(precision, *match):
    return {"match": list(match), "precision": precision}


def config_of(model, params=INT8, exclude=()):
    """The ModelOpt config of ``ptq`` params for ``model``."""
    return quant_config(model, LayerPrecisions.of(params["precision"], params["layers"]), exclude, params)


def quantized_network(inputs):
    model = network()
    mtq.quantize(model, config_of(model, exclude=["1"]), lambda module: module(inputs))
    return model


def test_a_quantized_checkpoint_restores_the_same_fake_quantized_model(tmp_path):
    inputs = torch.randn(32, 4)
    model = quantized_network(inputs)
    path = quantization.save(model, tmp_path / "q.pth", {"precision": "int8", "method": "ptq", "excluded": ["1"]})
    assert quantization.is_quantized(path)
    restored = quantization.read(path)
    assert restored.quantization["method"] == "ptq" and restored.dtype == quantization.FLOAT32
    rebuilt = restored.restore(network())
    torch.testing.assert_close(rebuilt(inputs), model(inputs), rtol=0, atol=0)
    assert any(name.endswith("input_quantizer") for name, _ in rebuilt.named_modules())


def test_plain_and_unknown_checkpoints_are_not_read_as_quantized(tmp_path):
    torch.save(network().state_dict(), tmp_path / "plain.pth")
    assert not quantization.is_quantized(tmp_path / "plain.pth")
    with pytest.raises(ValueError, match="not a quantized checkpoint"):
        quantization.read(tmp_path / "plain.pth")
    with zipfile.ZipFile(tmp_path / "other.pth", "w") as archive:
        archive.writestr(quantization.METADATA_MEMBER, json.dumps({"format": "khai.quantized-checkpoint.v9"}))
    with pytest.raises(ValueError, match="Unsupported quantized checkpoint format"):
        quantization.read(tmp_path / "other.pth")


def test_an_fp16_cast_keeps_the_named_modules_in_fp32_and_still_runs(tmp_path):
    precisions = LayerPrecisions.of("fp16", [entry("fp32", "1")])
    model = quantization.cast_layers(network(), precisions)
    assert model[0].weight.dtype == torch.float16 and model[1].weight.dtype == torch.float32
    output = model(torch.randn(3, 4).half())
    assert output.dtype == torch.float16 and torch.isfinite(output).all()
    # as this version records it, and as KHAI 0.2 did
    for record in ({"precision": "fp16", **precisions.record}, {"precision": "fp16", "excluded": ["1"]}):
        path = quantization.save(model, tmp_path / "half.pth", record)
        restored = quantization.read(path).restore(network())
        assert restored[1].weight.dtype == torch.float32 and restored(torch.randn(3, 4).half()).dtype == torch.float16


def test_a_module_runs_at_its_own_precision_inside_a_parent_at_another():
    model = torch.nn.Sequential(network(), torch.nn.Linear(2, 2))
    quantization.cast_layers(model, LayerPrecisions.of("fp32", [entry("fp16", "0"), entry("fp32", "0.1")]))
    assert [model[0][0].weight.dtype, model[0][1].weight.dtype, model[0][2].weight.dtype, model[1].weight.dtype] == [
        torch.float16, torch.float32, torch.float16, torch.float32]
    assert model(torch.randn(3, 4)).dtype == torch.float32


@pytest.mark.parametrize(("params", "input_cfg", "algorithm"), [
    ({**INT8}, {"num_bits": 8, "axis": None}, "max"),
    ({**INT8, "algorithm": "percentile", "percentile": 99.9}, {"num_bits": 8, "axis": None, "calibrator": "histogram"}, None),
    ({**INT8, "algorithm": "smoothquant", "alpha": 0.5}, {"num_bits": 8, "axis": None},
     {"method": "smoothquant", "alpha": 0.5}),
])
def test_the_int8_config_follows_the_calibration_algorithm(params, input_cfg, algorithm):
    config = config_of(Upsampler(), params, ["up"])
    entries = config["quant_cfg"]
    assert entries["*input_quantizer"] == input_cfg and config["algorithm"] == algorithm
    assert entries["*weight_quantizer"]["axis"] == 0
    assert entries["up.*"] == {"enable": False}
    whole = config_of(Upsampler(), {**INT8, "per_channel_weights": False})["quant_cfg"]
    assert whole["*weight_quantizer"]["axis"] is None and "up.weight_quantizer" not in whole
    fp8 = config_of(Upsampler(), {**INT8, "precision": "fp8"})["quant_cfg"]
    assert fp8["*weight_quantizer"] == {"num_bits": (4, 3), "axis": None} and "up.weight_quantizer" not in fp8


class Upsampler(torch.nn.Module):
    """A convolution and a transposed one, whose channel counts tell their weight axes apart."""

    def __init__(self):
        super().__init__()
        self.down, self.up = torch.nn.Conv2d(3, 4, 3), torch.nn.ConvTranspose2d(4, 6, 2)

    def forward(self, inputs):
        return self.up(self.down(inputs))


def test_a_restored_fp8_checkpoint_saturates_a_value_over_its_range(tmp_path):
    model, inputs = network(), torch.randn(32, 4)
    params = {**INT8, "precision": "fp8"}
    mtq.quantize(model, config_of(model, params), lambda module: module(inputs))
    path = quantization.save(model, tmp_path / "fp8.pth", {"precision": "fp8", "default_precision": "fp8"})
    restored = quantization.read(path).restore(network())
    peak = inputs.abs().max()
    torch.testing.assert_close(restored[0].input_quantizer(torch.tensor([-9.0, 9.0]) * peak),
                               torch.stack([-peak, peak]))


def test_a_transposed_convolution_has_a_scale_per_output_channel():
    model, inputs = Upsampler(), torch.randn(1, 3, 8, 8)
    mtq.quantize(model, config_of(model), lambda module: module(inputs))
    assert model.down.weight_quantizer.amax.flatten().shape == (4,)
    assert model.up.weight_quantizer.amax.shape == (1, 6, 1, 1)


def test_only_the_named_modules_are_quantized_and_the_last_match_wins():
    inputs = torch.randn(1, 3, 8, 8)

    def enabled(*layers, precision="fp16", exclude=()):
        model = torch.nn.Sequential(Upsampler())
        params = {**INT8, "precision": precision, "layers": list(layers)}
        mtq.quantize(model, config_of(model, params, exclude), lambda module: module(inputs))
        return {name for name, module in model.named_modules() if name.endswith("_quantizer") and module.is_enabled}

    up, down = ({f"0.{name}.{kind}_quantizer" for kind in ("input", "weight")} for name in ("up", "down"))
    assert enabled(entry("int8", "0.up")) == up
    assert enabled(entry("int8", "*"), entry("fp16", "*.up")) == down
    assert enabled(entry("fp16", "0"), entry("int8", "0.up"), precision="int8") == up
    assert enabled(entry("int8", "0"), exclude=["*.up"]) == down


@pytest.mark.parametrize("algorithm", ["entropy", "percentile", "mse"])
def test_histogram_algorithms_calibrate_every_enabled_quantizer(algorithm):
    inputs = torch.randn(64, 4)
    params = {**INT8, "algorithm": algorithm, "percentile": 99.9 if algorithm == "percentile" else None}
    model = network()
    mtq.quantize(model, config_of(model, params))
    calibrate_histogram(model, lambda module: module(inputs), params)
    ranges = [module.amax for name, module in model.named_modules() if name.endswith("_quantizer") and module.is_enabled]
    assert ranges and all(torch.isfinite(value).all() and (value > 0).all() for value in ranges)


class WithUnusedBranch(torch.nn.Module):
    """A module whose ``unused`` layer the forward never calls (like ``nn.MultiheadAttention``'s out_proj)."""

    def __init__(self):
        super().__init__()
        self.used, self.unused = torch.nn.Linear(4, 4), torch.nn.Linear(4, 4)

    def forward(self, inputs):
        return self.used(inputs)


@pytest.mark.parametrize("algorithm", ["max", "entropy", "percentile", "mse"])
def test_a_quantizer_the_calibration_never_runs_is_disabled_and_reported(algorithm):
    inputs = torch.randn(16, 4)
    params = {**INT8, "algorithm": algorithm, "percentile": 99.9 if algorithm == "percentile" else None}
    model = WithUnusedBranch()
    config = config_of(model, params)
    mtq.quantize(model, config, (lambda module: module(inputs)) if config["algorithm"] is not None else None)
    if config["algorithm"] is None:
        calibrate_histogram(model, lambda module: module(inputs), params)
    assert disable_uncalibrated(model) == ["unused"]
    assert model.used.input_quantizer.is_enabled and not model.unused.input_quantizer.is_enabled
    assert torch.isfinite(model(inputs)).all()


def test_the_calibration_takes_all_the_first_or_a_seeded_pick():
    assert len(picked(range(10), 20, None)) == 10 and picked(range(10), 3, None) == [0, 1, 2]
    assert picked(range(10), 3, 5) == picked(range(10), 3, 5) != picked(range(10), 3, None)


class QuantizeJob:
    """A tiny SigLIP checkpoint and calibration set staged as a Job's artifacts."""

    def __init__(self, staged, root: Path) -> None:
        self.root, self.staged = root, staged
        self.artifacts = JobArtifacts(root / "inputs", root / "outputs")
        data = root / "calibration-source"
        (data / "images").mkdir(parents=True)
        rows = []
        for index in range(6):
            Image.new("RGB", (8, 8), (40 * index, 255 - 40 * index, 90)).save(data / f"images/{index}.png")
            rows.append({"sample_id": str(index), "file_name": f"{index}.png", "identity": str(index % 3)})
        (data / "annotations.jsonl").write_text("".join(json.dumps(row) + "\n" for row in rows))
        self.calibration = snapshot_dataset(self.artifacts, data, DatasetKind("calibration", FORMAT))
        self.checkpoint = self.artifacts.put_file(staged.checkpoint, ArtifactSchema.CHECKPOINT)
        self.config = json.loads(json.dumps(staged.configuration(), default=str))
        self.jobs = 0

    def request(self, calibrated: bool = True) -> dict:
        calibration = {"calibration": self.calibration, "calibration_role": "calibration"} if calibrated else {}
        return {"schema_version": 1, "model": "siglip2-pas", "pack": "siglip2-pas", "config": self.config,
                "checkpoint": self.checkpoint, **calibration}

    def context(self) -> JobContext:
        self.jobs += 1
        workspace = self.root / f"workspace-{self.jobs}"
        workspace.mkdir()
        return JobContext(self.artifacts, workspace)

    def pack(self, operation: str = Operation.EVALUATE, **export):
        config = json.loads(json.dumps(self.config))
        config["export"].update({"on_cpu": True, "input_height": 8, "input_width": 8, **export})
        pack = open_pack({"model": "siglip2-pas", "pack": "siglip2-pas", "config": config})
        pack.prepare(operation)
        return pack


@pytest.fixture
def job(staged_model, tmp_path):
    return QuantizeJob(staged_model, tmp_path)


@pytest.mark.parametrize("staged_model", ["fixed"], indirect=True)
def test_int8_quantizes_the_image_tower_and_exports_qdq_graphs_with_their_metadata(job, tmp_path):
    # the params a Job carries: the host's shipped defaults (the worker fills nothing in), the sample count and seed set
    params = {**method_params(Module.QUANTIZE, "ptq"), "precision": "int8", "calibration_samples": 4, "seed": 3}
    result = Ptq(params).run(job.request(), job.context())
    Quantized.check(result)
    assert result["excluded"] == ["*text_model*", "backbone.inner.vision_model.head.attention.out_proj"]
    assert result["calibration"] == {"dataset": job.calibration["sha256"], "role": "calibration", "samples": 4,
                                     "algorithm": "max", "seed": 3}
    checkpoint = job.artifacts.path(result["checkpoint"])

    evaluated = job.pack()
    evaluated.load(checkpoint)
    assert evaluated.quantization["precision"] == "int8"
    reference = job.pack()
    reference.load(job.staged.checkpoint)
    row = {"sample_id": "0", "file_name": "0.png", "identity": "0"}
    images = job.root / "calibration-source/images"
    quantized, floating = (pack.predict(row, images)["embedding"] for pack in (evaluated, reference))
    assert float(quantized @ floating) > 0.9

    exporter = job.pack(Operation.EXPORT, encoder_type="separate", image_input="uint8")
    exporter.load(checkpoint)
    vision, text = exporter.export(tmp_path / "onnx")
    document = parse_export_metadata(json.loads((tmp_path / "onnx/export.json").read_text()))
    assert isinstance(document, ExportMetadata)
    assert document.quantization.precision == "int8" and document.quantization.checkpoint == document.source
    assert document.graphs[0].inputs[0].dtype == "uint8" and document.graphs[0].preprocess[0].normalize.in_graph
    operators = {name: {node.op_type for node in onnx.load(str(path)).graph.node} for name, path in
                 (("vision", vision), ("text", text))}
    assert "QuantizeLinear" in operators["vision"] and "QuantizeLinear" not in operators["text"]
    # the layers without Q/DQ nodes run in FP16 in the text graph too
    assert document.quantization.default_precision == "int8" and document.opset_version == 19
    for path in (vision, text):
        weights = {tensor.data_type for tensor in onnx.load(str(path)).graph.initializer if tensor.dims}
        assert onnx.TensorProto.FLOAT16 in weights and onnx.TensorProto.FLOAT not in weights
    options = onnxruntime.SessionOptions()
    options.graph_optimization_level = onnxruntime.GraphOptimizationLevel.ORT_DISABLE_ALL   # Q/DQ as float math
    session = onnxruntime.InferenceSession(str(vision), options, providers=["CPUExecutionProvider"])
    pixels = torch.randint(0, 256, (2, 3, 8, 8), dtype=torch.uint8)
    [actual] = session.run(None, {"image": pixels.numpy()})
    with torch.no_grad():
        processor = exporter.data.processor.image_processor
        mean, std = (torch.tensor(values).view(1, -1, 1, 1) for values in (processor.image_mean, processor.image_std))
        expected = exporter.model.encode_image({"pixel_values": (pixels.float() * processor.rescale_factor - mean) / std})
    cosine = torch.nn.functional.cosine_similarity(torch.from_numpy(actual), expected)
    assert (cosine > 0.99).all()


@pytest.mark.parametrize("staged_model", ["fixed"], indirect=True)
def test_the_quantize_command_takes_a_checkpoint_and_a_calibration_folder(job, tmp_path, capsys):
    (tmp_path / "config.json").write_text(json.dumps(job.config))
    cli.main(["quantize", "--checkpoint", str(job.staged.checkpoint), "--model", "siglip2-pas", "--config",
              str(tmp_path / "config.json"), "--calibration", str(job.root / "calibration-source"),
              "--param", "precision=int8", "--param", "calibration_samples=4", "--output", str(tmp_path / "out")])
    result = json.loads(capsys.readouterr().out)
    assert result["checkpoint"]["path"] == "model.quantized.pth" and result["calibration"]["samples"] == 4
    assert quantization.read(tmp_path / "out/model.quantized.pth").quantization["default_precision"] == "int8"


@pytest.mark.parametrize("staged_model", ["fixed"], indirect=True)
def test_fp16_exports_float16_graphs_without_qdq(job, tmp_path):
    result = Ptq(method_params(Module.QUANTIZE, "ptq")).run(job.request(calibrated=False), job.context())
    assert result["calibration"] is None and result["provenance"]["explicit"] is False
    exporter = job.pack(Operation.EXPORT, encoder_type="separate")
    exporter.load(job.artifacts.path(result["checkpoint"]))
    vision, _ = exporter.export(tmp_path / "onnx")
    document = parse_export_metadata(json.loads((tmp_path / "onnx/export.json").read_text()))
    assert document.quantization.precision == "fp16" and document.graphs[0].inputs[0].dtype == "float16"
    assert "QuantizeLinear" not in {node.op_type for node in onnx.load(str(vision)).graph.node}


@pytest.mark.parametrize("staged_model", ["fixed"], indirect=True)
def test_an_fp16_checkpoint_with_fp32_layers_exports_both(job, tmp_path):
    params = {**FP16, "layers": [entry("fp32", "*vision_model.encoder.layers.0.mlp*")]}
    result = Ptq(params).run(job.request(calibrated=False), job.context())
    exporter = job.pack(Operation.EXPORT, encoder_type="separate")
    exporter.load(job.artifacts.path(result["checkpoint"]))
    vision, _ = exporter.export(tmp_path / "onnx")
    weights = {tensor.name: tensor.data_type for tensor in onnx.load(str(vision)).graph.initializer if tensor.dims}
    kept = {kind for name, kind in weights.items() if ".layers.0.mlp." in name}
    assert kept == {onnx.TensorProto.FLOAT} and onnx.TensorProto.FLOAT16 in weights.values()


@pytest.mark.parametrize("staged_model", ["fixed"], indirect=True)
def test_fp8_exports_standard_fp8_qdq_nodes(job, tmp_path):
    result = Ptq({**INT8, "precision": "fp8"}).run(job.request(), job.context())
    assert result["precision"] == "fp8" and result["provenance"]["per_channel_weights"] is False
    exporter = job.pack(Operation.EXPORT, encoder_type="separate")
    exporter.load(job.artifacts.path(result["checkpoint"]))
    vision, _ = exporter.export(tmp_path / "onnx")
    document = parse_export_metadata(json.loads((tmp_path / "onnx/export.json").read_text()))
    assert document.quantization.precision == "fp8" and document.opset_version == 19
    model = onnx.load(str(vision))
    assert {node.domain for node in model.graph.node} == {""}
    zeros = {node.input[2] for node in model.graph.node if node.op_type in ("QuantizeLinear", "DequantizeLinear")}
    kinds = {tensor.name: tensor.data_type for tensor in model.graph.initializer}
    kinds |= {node.output[0]: node.attribute[0].t.data_type for node in model.graph.node if node.op_type == "Constant"}
    assert zeros and {kinds[name] for name in zeros} == {onnx.TensorProto.FLOAT8E4M3FN}
    assert onnx.TensorProto.FLOAT16 in kinds.values()
    options = onnxruntime.SessionOptions()
    options.graph_optimization_level = onnxruntime.GraphOptimizationLevel.ORT_DISABLE_ALL
    session = onnxruntime.InferenceSession(str(vision), options, providers=["CPUExecutionProvider"])
    pixels = torch.randn(2, 3, 8, 8)
    [actual] = session.run(None, {session.get_inputs()[0].name: pixels.numpy()})
    with torch.no_grad():
        expected = exporter.model.encode_image({"pixel_values": pixels})
    assert (torch.nn.functional.cosine_similarity(torch.from_numpy(actual), expected) > 0.99).all()


@pytest.mark.parametrize("staged_model", ["fixed"], indirect=True)
def test_quantize_rejects_a_quantized_input_and_what_a_checkpoint_cannot_hold(job):
    with pytest.raises(ValueError, match="runs inside a Job"):
        Ptq(INT8).run(job.request(), None)
    result = Ptq(FP16).run(job.request(calibrated=False), job.context())
    with pytest.raises(ValueError, match="already quantized"):
        Ptq(INT8).run({**job.request(), "checkpoint": result["checkpoint"]}, job.context())
    for params, calibrated, message in (
        ({**INT8, "layers": [entry("fp16", "typo")]}, True, "No module of the model matches 'typo'"),
        ({**INT8, "layers": [entry("fp32", "*mlp*")]}, True, "quantize the export"),
        ({**FP16, "layers": [entry("int8", "*text_model*")]}, True, "No int8 layer is left"),
        (INT8, False, "int8 needs calibration data"),
        (FP16, True, "FP16 is not calibrated"),
    ):
        with pytest.raises(ValidationError, match=message):
            Ptq(params).run(job.request(calibrated), job.context())


@pytest.mark.parametrize("staged_model", ["fixed"], indirect=True)
def test_layers_kept_in_fp16_get_no_quantizer(job):
    kept = entry("fp16", "*vision_model.encoder.layers.0.mlp*")
    result = Ptq({**INT8, "layers": [kept]}).run(job.request(), job.context())
    assert result["method"] == "ptq" and result["layers"] == [kept] and result["excluded"][0] == "*text_model*"
    pack = job.pack()
    pack.load(job.artifacts.path(result["checkpoint"]))
    enabled = {name for name, module in pack.model.named_modules()
               if name.endswith("input_quantizer") and module.is_enabled}
    assert enabled and not any(".layers.0.mlp." in name for name in enabled)


@pytest.mark.parametrize("staged_model", ["fixed"], indirect=True)
def test_the_export_component_stores_export_json_and_every_file_it_lists(job):
    config = json.loads(json.dumps(job.config))
    config["export"].update(on_cpu=True, input_height=8, input_width=8, encoder_type="separate")
    component = ExportOp(bind({"model": "siglip2-pas", "pack": "siglip2-pas", "config": config, "options": {}}))
    assert component.descriptor.id == "export.siglip2-pas" and component.descriptor.kind == "exporter"
    result = component.invoke_with_context({"schema_version": 1, "checkpoint": job.checkpoint}, job.context())
    Exported.check(result)
    document = ExportMetadata.parse(job.artifacts.read_json(result["metadata"]))
    listed = [entry.sha256 for graph in document.graphs for entry in (graph.file, *graph.external_data)]
    listed += [entry.sha256 for entry in document.sidecars]
    assert [file["sha256"] for file in result["files"]] == listed
    assert {file["schema"] for file in result["files"]} == {"model-onnx", "model-export-sidecar"}
    assert result["metadata"]["schema"] == "model-export-metadata"


def cuda_extension():
    """ModelOpt's CUDA extension, or None where it cannot be built (no CUDA toolkit / ninja)."""
    return extensions.get_cuda_ext() if torch.cuda.is_available() else None


@pytest.mark.gpu
@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs a CUDA GPU")
@pytest.mark.parametrize("staged_model", ["fixed"], indirect=True)
def test_a_cuda_export_without_modelopts_cuda_extension_fails_typed_instead_of_crashing(job, tmp_path, monkeypatch):
    result = Ptq(INT8).run(job.request(), job.context())
    exporter = job.pack(Operation.EXPORT, encoder_type="separate", on_cpu=False)
    exporter.load(job.artifacts.path(result["checkpoint"]))
    monkeypatch.setattr(extensions, "get_cuda_ext", lambda *args, **kwargs: None)
    with pytest.raises(CapabilityError, match="export.on_cpu") as raised:
        exporter.export(tmp_path / "onnx")
    assert raised.value.code == "not_available" and not (tmp_path / "onnx" / "export.json").exists()


@pytest.mark.gpu
@pytest.mark.skipif(cuda_extension() is None, reason="needs ModelOpt's CUDA extension (CUDA toolkit + ninja)")
@pytest.mark.parametrize("staged_model", ["fixed"], indirect=True)
def test_a_quantized_model_exports_on_the_gpu_with_modelopts_cuda_extension(job, tmp_path):
    result = Ptq(INT8).run(job.request(), job.context())
    exporter = job.pack(Operation.EXPORT, encoder_type="separate", on_cpu=False)
    exporter.load(job.artifacts.path(result["checkpoint"]))
    vision, _ = exporter.export(tmp_path / "onnx")
    assert "QuantizeLinear" in {node.op_type for node in onnx.load(str(vision)).graph.node}


@pytest.mark.gpu
@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs a CUDA GPU")
@pytest.mark.parametrize("staged_model", ["fixed"], indirect=True)
def test_int8_calibrates_and_restores_on_the_gpu(job):
    job.config["device"] = "cuda:0"
    result = Ptq(INT8).run(job.request(), job.context())
    pack = job.pack()
    pack.load(job.artifacts.path(result["checkpoint"]))
    quantizers = [module for name, module in pack.model.named_modules() if name.endswith("input_quantizer")]
    assert all(module.amax.is_cuda for module in quantizers if module.is_enabled)
    row = {"sample_id": "0", "file_name": "0.png", "identity": "0"}
    embedding = pack.predict(row, job.root / "calibration-source/images")["embedding"]
    assert abs(float(embedding @ embedding) - 1) < 1e-3
