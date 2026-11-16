# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""train -> infer -> export as operation Jobs (``khai-op run --job job.json``) on the Lightning trainer: the template
pack, and SigLIP2 with offline Weights & Biases tracking, on CPU. The manifest lists and classifies every output."""
import hashlib
import json
from pathlib import Path
import shutil
import subprocess
import sys

from PIL import Image
import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("pytorch_lightning")
onnxruntime = pytest.importorskip("onnxruntime")
pytest.importorskip("onnx")

from khai.core.cv.container import MANIFEST_FILE, RESULT_FILE, Exit, JobRequest, Stage
from khai.core.cv.payloads import OPERATION_TYPE
from khai.core.cv.schema.packs import WORKER_MODULE, PackResult
from khai_pytorch.ops.models._template.model.network import TemplateNetwork
from khai_pytorch.ops.plugin import PLUGIN as MODEL_PLUGIN
from siglip2_support import single_thread, staged_model  # noqa: F401

pytestmark = pytest.mark.integration
TEMPLATE = MODEL_PLUGIN.packs_root / "_template"


class Jobs:
    """Write Jobs under ``root`` and run them with ``khai-op run``; each Job gets its own inputs and outputs."""

    def __init__(self, root: Path) -> None:
        self.root, self.count = root, 0

    def run(self, payload: dict, inputs: Path) -> tuple[int, Path, dict, dict]:
        """``(exit code, outputs, result.json, manifest files by path)`` of one Job."""
        self.count += 1
        directory = self.root / f"job-{self.count}"
        directory.mkdir()
        request = {"operation": payload["operation"], "payload_type": OPERATION_TYPE, "payload": payload,
                   "plan_id": "plan_l", "project_id": "project_l", "run_id": "run_l", "stage": Stage.PLANNING.value,
                   "step_id": payload["operation"], "idempotency_key": f"{self.count}" * 64}
        (directory / "job.json").write_text(json.dumps(JobRequest.check(request, "job")))
        outputs = directory / "outputs"
        completed = subprocess.run([sys.executable, "-m", WORKER_MODULE, "run", "--job", str(directory / "job.json"),
                                    "--inputs", str(inputs), "--outputs", str(outputs)], capture_output=True, text=True)
        result = json.loads((outputs / RESULT_FILE).read_text())
        manifest = json.loads((outputs / MANIFEST_FILE).read_text())
        files = {entry["path"]: entry for entry in manifest["files"]}
        for path, entry in files.items():
            assert hashlib.sha256((outputs / path).read_bytes()).hexdigest() == entry["sha256"], path
        assert completed.returncode == Exit.SUCCEEDED, (result, completed.stderr[-2000:])
        return completed.returncode, outputs, PackResult.check(result), files


def payload(operation: str, model: str, pack: Path, config: dict, **fields) -> dict:
    return {"contract_version": 1, "operation": operation, "model": model, "pack": str(pack), "checkpoint": "model.pth",
            "config": config, "output": ".", **fields}


def test_template_trains_infers_and_exports_as_jobs(tmp_path):
    inputs = tmp_path / "inputs"
    (inputs / "data/images").mkdir(parents=True)
    rows = [{"image_id": i, "file_name": f"{i}.png", "grounding": {"expression_id": 0, "sent_id": 0,
                                                                   "expression": "the object", "regions": []}}
            for i in range(4)]
    (inputs / "data/annotations.jsonl").write_text("".join(json.dumps(row) + "\n" for row in rows))
    torch.save(TemplateNetwork({}).state_dict(), inputs / "model.pth")
    data = {"manifest": "data/annotations.jsonl", "images": "data/images"}
    jobs = Jobs(tmp_path)

    _, trained, result, files = jobs.run(payload("train", "my-model", TEMPLATE, {"epochs": 2, "batch_size": 2},
                                                 training=data), inputs)
    assert result["checkpoint"] == "model.pth" and "tracking" not in result
    assert files["model.pth"]["schema"] == "model-checkpoint"
    assert files["resume.ckpt"]["schema"] == "model-training-state"
    assert [record["epoch"] for record in json.loads((trained / "training.json").read_text())] == [1, 2]
    progress = [json.loads(line) for line in (trained.parent / "progress.jsonl").read_text().splitlines()]
    assert {line["phase"] for line in progress} == {"train", "end"} and progress[-1]["message"] == "succeeded"

    shutil.copy(trained / "model.pth", inputs / "model.pth")
    _, inferred, result, files = jobs.run(payload("infer", "my-model", TEMPLATE, {}, dataset=data), inputs)
    assert (result["predictions"], result["count"]) == ("predictions.jsonl", 4)
    predictions = [json.loads(line) for line in (inferred / "predictions.jsonl").read_text().splitlines()]
    assert len(predictions) == 4 and "predictions.jsonl" in files

    _, exported, result, files = jobs.run(payload("export", "my-model", TEMPLATE, {}), inputs)
    assert (result["exported"], result["export_metadata"]) == (["model.onnx"], "export.json")
    assert files["model.onnx"]["schema"] == "model-onnx"
    metadata = json.loads((exported / "export.json").read_text())
    assert (metadata["schema"], metadata["model"], [graph["file"]["path"] for graph in metadata["graphs"]]) == \
        ("khai.export.v1", "my-model", ["model.onnx"])
    assert metadata["source"] == hashlib.sha256((inputs / "model.pth").read_bytes()).hexdigest()
    assert metadata["quantization"] is None and metadata["graphs"][0]["inputs"][0]["shape"][0] == "batch"
    session = onnxruntime.InferenceSession(str(exported / "model.onnx"), providers=["CPUExecutionProvider"])
    trained_score = torch.load(inputs / "model.pth", weights_only=True)["score"].numpy()
    [score] = session.run(None, {name.name: torch.zeros(2, 3, 8, 8).numpy() for name in session.get_inputs()})
    assert score.tolist() == trained_score.tolist()


@pytest.mark.parametrize("staged_model", ["fixed"], indirect=True)
def test_siglip2_trains_with_offline_tracking_then_exports_and_infers_as_jobs(staged_model, tmp_path):
    inputs = tmp_path / "inputs"
    (inputs / "data/images").mkdir(parents=True)
    rows = []
    for index in range(4):
        color = "red" if index % 2 else "blue"
        Image.new("RGB", (8, 8), color).save(inputs / f"data/images/{index}.png")
        rows.append({"sample_id": str(index), "file_name": f"{index}.png", "caption": f"{color} shirt",
                     "image_attr_values": [index % 2], "text_attr_values": [index % 2],
                     "image_accessory_ids": [], "text_accessory_ids": []})
    (inputs / "data/annotations.jsonl").write_text("".join(json.dumps(row) + "\n" for row in rows))
    shutil.copy(staged_model.checkpoint, inputs / "model.pth")
    config = json.loads(json.dumps(staged_model.configuration(), default=str))
    config["train"].update(num_epochs=1, log_every_n_steps=1)
    config["wandb"].update(enable=True, mode="offline", project="khai-siglip2-tests", name="e2e")
    config["export"].update(on_cpu=True, input_height=8, input_width=8)
    data = {"manifest": "data/annotations.jsonl", "images": "data/images"}
    jobs = Jobs(tmp_path)

    _, trained, result, files = jobs.run(payload("train", "siglip2-pas", "siglip2-pas", config, training=data), inputs)
    tracking = result["tracking"]
    assert (tracking["provider"], tracking["mode"], tracking["project"]) == ("wandb", "offline", "khai-siglip2-tests")
    assert files["tracking/run.json"]["schema"] == "experiment-tracking"
    assert any(path.endswith(f"run-{tracking['run_id']}.wandb") and entry["schema"] == "experiment-tracking"
               for path, entry in files.items())
    assert files["resume.ckpt"]["schema"] == "model-training-state" and files["model.pth"]["schema"] == "model-checkpoint"

    shutil.copy(trained / "model.pth", inputs / "model.pth")
    _, exported, result, files = jobs.run(payload("export", "siglip2-pas", "siglip2-pas", config), inputs)
    assert result["exported"] == ["model.onnx"]
    assert {"model.onnx", "export.json", "model_config.json"} <= set(files)
    assert any(path.startswith("model_processor/") for path in files)
    session = onnxruntime.InferenceSession(str(exported / "model.onnx"), providers=["CPUExecutionProvider"])
    assert [value.name for value in session.get_inputs()] == ["image", "input_ids", "attention_mask"]

    _, inferred, result, _ = jobs.run(payload("infer", "siglip2-pas", "siglip2-pas", config,
                                              dataset={"manifest": "data/annotations.jsonl", "images": "data/images"}),
                                      inputs)
    predictions = [json.loads(line) for line in (inferred / "predictions.jsonl").read_text().splitlines()]
    assert result["count"] == len(predictions) == 4
