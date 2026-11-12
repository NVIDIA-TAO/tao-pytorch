# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Fixed-resolution ONNX export (the shared ``Exporter``) and explicit TensorRT engine builds from staged inputs."""
import json
import shutil
import subprocess
from copy import deepcopy
from pathlib import Path
from typing import Any

import torch
from torch import nn

try:
    import onnx
except ImportError:
    onnx = None

from khai_pytorch.ops.components.exporter import Exporter
from khai_pytorch.ops.components.exporter import ExportSpec
from khai_pytorch.ops.models.siglip2.utils.experiment import required_path


class VisionExport(nn.Module):
    """Normalized fixed-resolution vision embeddings."""

    def __init__(self, model: nn.Module) -> None:
        """Retain the dual encoder for export."""
        super().__init__()
        self.model = model

    def forward(self, image: torch.Tensor) -> torch.Tensor:
        """Export preprocessed image tensors without embedding a PIL preprocessing pipeline."""
        return self.model.encode_image({"pixel_values": image})


class TextExport(VisionExport):
    """Normalized tokenized text embeddings."""

    def forward(self, input_ids: torch.Tensor, attention_mask: torch.Tensor) -> torch.Tensor:
        """Export integer token IDs and attention masks."""
        return self.model.encode_text({"input_ids": input_ids, "attention_mask": attention_mask})


class CombinedExport(VisionExport):
    """Both embedding towers and their learned similarity calibration."""

    def forward(self, image: torch.Tensor, input_ids: torch.Tensor, attention_mask: torch.Tensor) -> tuple:
        """Return normalized features, exp(logit_scale), and logit_bias."""
        return (self.model.encode_image({"pixel_values": image}),
                self.model.encode_text({"input_ids": input_ids, "attention_mask": attention_mask}),
                self.model.inner.logit_scale.exp(), self.model.inner.logit_bias)


class SigLIP2Exporter(Exporter):
    """Fixed-resolution combined or separate encoders, with the processor and the effective configuration beside
    them; the shared ``Exporter`` traces, checks and places the graphs and writes ``export.json``.
    """

    def specs(self, model: nn.Module, target: Path) -> list[ExportSpec]:
        """The combined graph, or the vision and text graphs (``export.encoder_type``)."""
        options = self.options()
        if model.backbone.is_dynamic:
            raise ValueError("NaFlex ONNX export requires a patch/mask export contract; fixed-resolution models are supported")
        architecture = model.inner.config.vision_config
        if options["input_channel"] != architecture.num_channels or options["input_height"] != architecture.image_size or options["input_width"] != architecture.image_size:
            raise ValueError("Export dimensions must match the staged fixed-resolution architecture")
        device = self.device()
        batch = max(1, options["batch_size"])
        image = torch.randn(batch, options["input_channel"], options["input_height"], options["input_width"], device=device)
        tokens = torch.zeros(batch, self.config["model"]["text_max_length"], dtype=torch.long, device=device)
        mask = torch.ones_like(tokens)
        if options["encoder_type"] == "separate":
            return [ExportSpec(VisionExport(model), (image,), ["image"], ["image_embedding"], target.stem + "_vision.onnx"),
                    ExportSpec(TextExport(model), (tokens, mask), ["input_ids", "attention_mask"], ["text_embedding"],
                               target.stem + "_text.onnx")]
        return [ExportSpec(CombinedExport(model), (image, tokens, mask), ["image", "input_ids", "attention_mask"],
                           ["image_embedding", "text_embedding", "logit_scale", "logit_bias"], target.name,
                           static_outputs=("logit_scale", "logit_bias"))]

    def sidecars(self, model: nn.Module, directory: Path, target: Path) -> None:
        """The image/text processor and the effective configuration (with the trained logit calibration)."""
        self.pack.data.processor.save_pretrained(directory / (target.stem + "_processor"))
        effective = deepcopy(self.config)
        effective["model"]["init_logit_scale"] = model.inner.logit_scale.detach().item()
        effective["model"]["init_logit_bias"] = model.inner.logit_bias.detach().item()
        (directory / (target.stem + "_config.json")).write_text(json.dumps(effective, indent=2, allow_nan=False))


def export_onnx(pack: Any, output: Path) -> list[Path]:
    """Export the loaded pack's encoders into ``output`` (``SigLIP2Exporter``); return the graph files."""
    if onnx is None:
        raise ImportError("ONNX export requires the optional onnx package")
    return pack.export(output)


def engine_command(config: dict[str, Any], executable: str) -> list[str]:
    """Build TensorRT 10 trtexec arguments from the actual ONNX input shapes."""
    if onnx is None:
        raise ImportError("TensorRT build preparation requires the optional onnx package")
    options = config["gen_trt_engine"]
    source = required_path(options["onnx_file"], "gen_trt_engine.onnx_file")
    if not options["trt_engine"] or options["trt_engine"] == "???":
        raise ValueError("Set gen_trt_engine.trt_engine to an output file")
    trt = options["tensorrt"]
    sizes = [trt[key + "_batch_size"] for key in ("min", "opt", "max")]
    if sizes != sorted(sizes):
        raise ValueError("TensorRT batch sizes must satisfy min <= opt <= max")
    command = [executable, f"--onnx={source}", f"--saveEngine={options['trt_engine']}", "--skipInference",
               f"--device={options['gpu_id']}", f"--memPoolSize=workspace:{trt['workspace_size']}"]
    graph = onnx.load(str(source), load_external_data=False).graph
    profiles = [[], [], []]
    for value in graph.input:
        shape = [dim.dim_value for dim in value.type.tensor_type.shape.dim]
        if not shape or any(size <= 0 for size in shape[1:]):
            raise ValueError("Only the ONNX batch dimension may be dynamic")
        if shape[0] > 0:
            if options["batch_size"] > 0 and options["batch_size"] != shape[0]:
                raise ValueError("Requested batch_size disagrees with the static ONNX batch")
            continue
        for profile, batch in zip(profiles, sizes):
            selected = options["batch_size"] if options["batch_size"] > 0 else batch
            profile.append(value.name + ":" + "x".join(map(str, [selected, *shape[1:]])))
    for name, profile in zip(("min", "opt", "max"), profiles):
        if profile:
            command.append(f"--{name}Shapes=" + ",".join(profile))
    if trt["data_type"] == "fp16":
        command.append("--fp16")
    if trt["layers_precision"]:
        command += ["--precisionConstraints=obey", "--layerPrecisions=" + ",".join(trt["layers_precision"])]
    if options["timing_cache"]:
        command.append(f"--timingCacheFile={options['timing_cache']}")
    if options["verbose"]:
        command.append("--verbose")
    return command


def generate_engine(config: dict[str, Any]) -> Path:
    """Run an installed trtexec and require its nonempty engine output; never install CUDA tools."""
    executable = shutil.which("trtexec")
    if executable is None:
        raise RuntimeError("TensorRT engine generation requires trtexec in PATH")
    command = engine_command(config, executable)
    destination = Path(config["gen_trt_engine"]["trt_engine"])
    if destination.exists():
        raise FileExistsError(destination)
    destination.parent.mkdir(parents=True, exist_ok=True)
    try:
        subprocess.run(command, check=True)
        if not destination.is_file() or not destination.stat().st_size:
            raise RuntimeError("trtexec did not produce a nonempty engine")
    except BaseException:
        destination.unlink(missing_ok=True)
        raise
    return destination
