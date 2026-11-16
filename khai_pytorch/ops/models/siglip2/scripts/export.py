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


# PIL resampling filters (``image_processor.resample``) -> export.json interpolation names.
INTERPOLATION = {0: "nearest", 2: "bilinear", 3: "bicubic"}
UINT8_PIXELS = "uint8"
PIXEL_RANGE = 256


class Normalize(nn.Module):
    """uint8 pixels -> the processor's normalized float pixels, inside the graph: ``(pixels * scale - mean) / std``."""

    def __init__(self, scale: float, mean: list[float], std: list[float]) -> None:
        """Keep the processor's rescale factor and per-channel mean and std."""
        super().__init__()
        self.scale = scale
        self.register_buffer("mean", torch.tensor(mean, dtype=torch.float32).view(1, -1, 1, 1), persistent=False)
        self.register_buffer("std", torch.tensor(std, dtype=torch.float32).view(1, -1, 1, 1), persistent=False)

    def forward(self, pixels: torch.Tensor) -> torch.Tensor:
        """Scale and normalize ``pixels`` (NCHW uint8) in float32."""
        return (pixels.float() * self.scale - self.mean) / self.std


class VisionExport(nn.Module):
    """Normalized fixed-resolution vision embeddings; ``pixels`` turns the graph's image input into model pixels."""

    def __init__(self, model: nn.Module, pixels: nn.Module | None = None) -> None:
        """Retain the dual encoder for export and the image input's conversion (none: preprocessed float pixels)."""
        super().__init__()
        self.model = model
        self.pixels = pixels if pixels is not None else nn.Identity()

    def forward(self, image: torch.Tensor) -> torch.Tensor:
        """Export image tensors without embedding a PIL preprocessing pipeline."""
        return self.model.encode_image({"pixel_values": self.pixels(image)})


class TextExport(VisionExport):
    """Normalized tokenized text embeddings."""

    def forward(self, input_ids: torch.Tensor, attention_mask: torch.Tensor) -> torch.Tensor:
        """Export integer token IDs and attention masks."""
        return self.model.encode_text({"input_ids": input_ids, "attention_mask": attention_mask})


class CombinedExport(VisionExport):
    """Both embedding towers and their learned similarity calibration."""

    def forward(self, image: torch.Tensor, input_ids: torch.Tensor, attention_mask: torch.Tensor) -> tuple:
        """Return normalized features, exp(logit_scale), and logit_bias."""
        return (self.model.encode_image({"pixel_values": self.pixels(image)}),
                self.model.encode_text({"input_ids": input_ids, "attention_mask": attention_mask}),
                self.model.inner.logit_scale.exp(), self.model.inner.logit_bias)


ROLES = {"image": "image", "input_ids": "input_ids", "attention_mask": "attention_mask",
         "image_embedding": "embedding", "text_embedding": "embedding"}


class SigLIP2Exporter(Exporter):
    """Fixed-resolution combined or separate encoders, with the processor and the effective configuration beside
    them; the shared ``Exporter`` traces, checks and places the graphs and writes ``export.json``. With
    ``export.image_input: uint8`` the image input takes resized uint8 pixels and normalizes them in the graph.
    """

    def specs(self, model: nn.Module, target: Path) -> list[ExportSpec]:
        """The combined graph, or the vision and text graphs (``export.encoder_type``)."""
        options = self.options()
        if model.backbone.is_dynamic:
            raise ValueError("NaFlex ONNX export requires a patch/mask export contract; fixed-resolution models are supported")
        architecture = model.inner.config.vision_config
        if options["input_channel"] != architecture.num_channels or options["input_height"] != architecture.image_size or options["input_width"] != architecture.image_size:
            raise ValueError("Export dimensions must match the staged fixed-resolution architecture")
        image, pixels = self._image_input(model)
        tokens = torch.zeros(image.shape[0], self.config["model"]["text_max_length"], dtype=torch.long, device=image.device)
        mask = torch.ones_like(tokens)
        steps = {"image": self._image_preprocess(), "text": self._text_preprocess(target)}
        space = self.pack.data_enhancer.embedding_space()
        embedding = {"image": {"id": space, "output": "image_embedding", "normalized": True},
                     "text": {"id": space, "output": "text_embedding", "normalized": True}}
        if options["encoder_type"] == "separate":
            return [ExportSpec(VisionExport(model, pixels), (image,), ["image"], ["image_embedding"],
                               target.stem + "_vision.onnx", name="vision", roles=ROLES,
                               preprocess=(steps["image"],), embeddings=(embedding["image"],)),
                    ExportSpec(TextExport(model), (tokens, mask), ["input_ids", "attention_mask"], ["text_embedding"],
                               target.stem + "_text.onnx", name="text", roles=ROLES,
                               preprocess=(steps["text"],), embeddings=(embedding["text"],))]
        return [ExportSpec(CombinedExport(model, pixels), (image, tokens, mask), ["image", "input_ids", "attention_mask"],
                           ["image_embedding", "text_embedding", "logit_scale", "logit_bias"], target.name,
                           static_outputs=("logit_scale", "logit_bias"), roles=ROLES,
                           preprocess=(steps["image"], steps["text"]),
                           embeddings=(embedding["image"], embedding["text"]))]

    def _image_input(self, model: nn.Module) -> tuple[torch.Tensor, nn.Module | None]:
        """The example image and its in-graph conversion: uint8 pixels and ``Normalize`` (``export.image_input``
        uint8), else normalized pixels in the weights' dtype and none.
        """
        options = self.options()
        shape = (max(1, options["batch_size"]), options["input_channel"], options["input_height"], options["input_width"])
        device = self.device()
        if options["image_input"] != UINT8_PIXELS:
            return torch.randn(*shape, device=device, dtype=next(model.parameters()).dtype), None
        normalize = self._normalization()
        pixels = Normalize(normalize["scale"], normalize["mean"], normalize["std"]).to(device)
        return torch.randint(0, PIXEL_RANGE, shape, dtype=torch.uint8, device=device), pixels

    def _normalization(self) -> dict[str, Any]:
        """The image processor's rescale factor, mean and std (mean 0 / std 1 when it does not normalize)."""
        processor = self.pack.data.processor.image_processor
        channels = self.options()["input_channel"]
        normalizes = getattr(processor, "do_normalize", True)
        return {"scale": float(processor.rescale_factor) if getattr(processor, "do_rescale", True) else 1.0,
                "mean": [float(value) for value in processor.image_mean] if normalizes else [0.0] * channels,
                "std": [float(value) for value in processor.image_std] if normalizes else [1.0] * channels}

    def _image_preprocess(self) -> dict[str, Any]:
        """How a raw image becomes the image input (``export.json`` image step)."""
        options = self.options()
        resample = int(self.pack.data.processor.image_processor.resample)
        if resample not in INTERPOLATION:
            raise ValueError(f"The image processor's resampling filter {resample} has no export.json interpolation")
        return {"kind": "image", "input": "image", "height": options["input_height"], "width": options["input_width"],
                "resize": INTERPOLATION[resample], "antialias": True, "color": "RGB", "layout": "NCHW",
                "normalize": {"in_graph": options["image_input"] == UINT8_PIXELS, **self._normalization()}}

    def _text_preprocess(self, target: Path) -> dict[str, Any]:
        """How a text becomes the token inputs: the saved processor's tokenizer (``sidecars``), padded to the
        model's text length.
        """
        return {"kind": "text", "input_ids": "input_ids", "attention_mask": "attention_mask",
                "tokenizer": target.stem + "_processor", "max_length": self.config["model"]["text_max_length"],
                "padding": "max_length", "truncation": True}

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
