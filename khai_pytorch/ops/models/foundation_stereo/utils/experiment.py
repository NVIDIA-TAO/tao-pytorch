# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Runtime validation of resolved experiments and the construction of the stereo network."""
import os
from pathlib import Path
from typing import Any

import torch
from torch import nn

from khai_pytorch.ops.models.foundation_stereo.model import NETWORKS, build_network
from khai_pytorch.ops.models.foundation_stereo.utils import checkpoint as weights
from khai_pytorch.ops.models.foundation_stereo.utils.ffs_checkpoint import load_ffs_pretrained

FAST_NETWORK = "fast_foundation_stereo"
STRICT = "strict"
PAD_DIVISOR = 32   # the cost volume and the feature pyramid need image sides that are multiples of 32


def required_path(value: str | None, name: str) -> Path:
    """Require an explicit existing local file; templates are not executable paths."""
    if not value or value == "???":
        raise ValueError(f"{name} must name a staged local asset")
    path = Path(value).expanduser()
    if not path.exists():
        raise ValueError(f"{name} does not exist: {path}")
    return path


def execution_device(config: dict[str, Any]) -> torch.device:
    """Resolve the requested device without silently falling back to CPU."""
    device = torch.device(config["device"])
    if device.type == "cuda":
        if not torch.cuda.is_available():
            raise RuntimeError("CUDA is configured but unavailable")
        if device.index is not None and device.index >= torch.cuda.device_count():
            raise ValueError(f"CUDA device is unavailable: {device}")
    return device


def validate_experiment(config: dict[str, Any]) -> None:
    """Validate related settings beyond individual schema fields."""
    model = config["model"]
    if len(model["hidden_dims"]) < model["n_gru_layers"]:
        raise ValueError("model.hidden_dims needs one width per GRU level (model.n_gru_layers)")
    if model["max_disparity"] % 4:
        raise ValueError("model.max_disparity must be a multiple of 4: the cost volume is built at 1/4 resolution")
    export = config["export"]
    if export["input_height"] % PAD_DIVISOR or export["input_width"] % PAD_DIVISOR:
        raise ValueError(f"export.input_height and export.input_width must be multiples of {PAD_DIVISOR}")
    if config["device"] == "cpu" and model["mixed_precision"]:
        raise ValueError("model.mixed_precision runs under CUDA autocast; use device cuda")


def refinement_iterations(config: dict[str, Any], section: str = "inference") -> int:
    """The GRU iterations of section (``inference`` or ``export``): its own ``iters``, else ``model.valid_iters``."""
    return config[section].get("iters") or config["model"]["valid_iters"]


def build_architecture(name: str, config: dict[str, Any], export: bool = False) -> nn.Module:
    """The network ``name`` without trained weights, on the configured device (a quantized checkpoint fills it)."""
    validate_experiment(config)
    return build_network(name, config, export=export).to(execution_device(config)).eval()


def build_model(name: str, config: dict[str, Any], checkpoint: str | Path, export: bool = False) -> nn.Module:
    """The network ``name`` with ``checkpoint`` loaded as ``checkpoint_loading`` says, in eval mode on the configured device.

    A Fast FoundationStereo checkpoint may be a released research file (a pickled module); its keys are remapped
    to this network and must match exactly.
    """
    if name not in NETWORKS:
        raise ValueError(f"Unknown stereo network {name!r}")
    path = required_path(str(checkpoint), "checkpoint")
    model = build_architecture(name, config, export)
    mode = config.get("checkpoint_loading", STRICT)
    if name == FAST_NETWORK:
        report = load_ffs_pretrained(model, os.fspath(path))
        if mode == STRICT and (report["missing"] or report["unexpected"]):
            raise ValueError(f"Checkpoint does not match the network: missing {report['missing'][:5]}, "
                             f"unexpected {report['unexpected'][:5]}")
    else:
        weights.load(model, path, mode)
    return model.eval()
