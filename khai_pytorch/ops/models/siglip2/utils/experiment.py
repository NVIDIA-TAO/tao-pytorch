# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Runtime validation of resolved experiments and staged assets."""
import os
from pathlib import Path
from typing import Any

import torch
from transformers import AutoConfig

from khai_pytorch.ops.models.backbones.siglip2 import siglip2
from khai_pytorch.ops.models.siglip2.model.dual_encoder import (
    SigLIP2DualEncoder,
    build_dual_encoder,
)
from khai_pytorch.ops.models.siglip2.utils.dual_checkpoint import PasCheckpoint
from khai_pytorch.ops.models.siglip2.utils.snapshot import release


def required_path(value: str | None, name: str) -> Path:
    """Require an explicit existing local file or directory; templates are not executable paths."""
    if not value or value == "???":
        raise ValueError(f"{name} must name a staged local asset")
    path = Path(value).expanduser()
    if not path.exists():
        raise ValueError(f"{name} does not exist: {path}")
    return path


def execution_device(config: dict[str, Any]) -> torch.device:
    """Resolve the requested device without silently falling back to CPU."""
    device = torch.device(config["device"])
    if device.type == "cuda" and "LOCAL_RANK" in os.environ:
        device = torch.device("cuda", config["train"]["gpu_ids"][int(os.environ["LOCAL_RANK"])])
    elif device.type == "cuda" and device.index is None:
        device = torch.device("cuda", config["train"]["gpu_ids"][0])
    if device.type == "cuda":
        if not torch.cuda.is_available():
            raise RuntimeError("CUDA is configured but unavailable")
        if device.index is not None and device.index >= torch.cuda.device_count():
            raise ValueError(f"CUDA device is unavailable: {device}")
    return device


def validate_experiment(config: dict[str, Any]) -> None:
    """Validate related numeric and scientific settings beyond individual schema fields."""
    train, data = config["train"], config["dataset"]
    if len(train["gpu_ids"]) != train["num_gpus"] or len(set(train["gpu_ids"])) != train["num_gpus"]:
        raise ValueError("train.gpu_ids must contain num_gpus distinct devices")
    scale = data["augmentation"]["scale"]
    if not 0 < scale[0] <= scale[1] <= 1:
        raise ValueError("dataset.augmentation.scale must satisfy 0 < min <= max <= 1")
    if data["augmentation"]["color_jitter"][-1] > 0.5:
        raise ValueError("Color-jitter hue must be at most 0.5")
    if train["siglip_loss_mask_mode"] != "none" and not data["train"]["include_attribute_metadata"]:
        raise ValueError("Metadata-aware loss requires dataset.train.include_attribute_metadata=true")
    if train["loss_type"] == "clip" and train["siglip_loss_mask_mode"] != "none":
        raise ValueError("CLIP loss does not support SigLIP metadata masks")
    if train["siglip_loss_mask_mode"].endswith("_positive") and train["triplet_loss_weight"] > 0:
        raise ValueError("Metadata-positive SigLIP masks require train.triplet_loss_weight=0: triplet loss treats "
                         "compatible pairs as negatives")
    if train["logit_scale_min"] > train["logit_scale_max"]:
        raise ValueError("Logit scale bounds must satisfy min <= max")
    checkpointer = train["checkpointer"]
    if checkpointer["enable_topk"] and (not checkpointer["monitor"] or checkpointer["mode"] is None):
        raise ValueError("Top-K checkpointing requires monitor and mode")


def architecture(config: dict[str, Any]) -> Any:
    """Read staged architecture metadata and verify release/text capacity without downloading."""
    options = config["model"]
    snapshot = required_path(options["snapshot"], "model.snapshot")
    required_path(str(snapshot / "config.json"), "model.snapshot/config.json")
    result = AutoConfig.from_pretrained(snapshot, local_files_only=True)
    variant = release(options["variant"])
    expected = "siglip2" if variant.is_dynamic else "siglip"
    if result.model_type != expected:
        raise ValueError(f"model.variant requires a {expected} architecture")
    if not variant.is_dynamic and options["image_size"] != result.vision_config.image_size:
        raise ValueError("model.image_size must match the staged architecture's vision_config.image_size")
    if options["text_max_length"] > result.text_config.max_position_embeddings:
        raise ValueError("model.text_max_length exceeds the staged architecture's capacity")
    return result


def build_model(config: dict[str, Any], checkpoint: str | Path) -> Any:
    """Load a full dual encoder with explicit checkpoint conversion and no network access."""
    validate_experiment(config)
    architecture(config)
    options = config["model"]
    source = PasCheckpoint(required_path(str(checkpoint), "checkpoint"), options["lora"])
    model = build_dual_encoder(options["variant"], options["snapshot"], source)
    for name in ("logit_scale", "logit_bias"):
        value = options["init_" + name]
        if value is not None:
            with torch.no_grad():
                getattr(model.inner, name).fill_(value)
    return model.to(execution_device(config), getattr(torch, config["dtype"])).eval()


def build_architecture(config: dict[str, Any]) -> Any:
    """The dual encoder ``build_model`` builds, uninitialized (a quantized checkpoint's weights are loaded into it),
    on the configured device and dtype.
    """
    validate_experiment(config)
    architecture(config)
    options = config["model"]
    model = SigLIP2DualEncoder(siglip2(options["variant"], str(required_path(options["snapshot"], "model.snapshot"))))
    return model.to(execution_device(config), getattr(torch, config["dtype"])).eval()
