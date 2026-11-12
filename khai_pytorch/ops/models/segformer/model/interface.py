# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""KHAI entry points into the network: build from configuration, load checkpoints, map class ids."""
import torch

from khai_pytorch.ops.models.segformer.utils import checkpoint as checkpoints
from khai_pytorch.ops.models.segformer.model.segformer import SegFormer


def build_network(config):
    """SegFormer from ``config['model']``; ``layer_norm_eps`` (optional) overrides TAO's LayerNorm eps."""
    options = config["model"]
    network = SegFormer(output_nc=config["num_classes"], embed_dim=options["embed_dim"], model=options["backbone"],
                        img_size=config["img_size"], freeze_backbone=options.get("freeze_backbone", False))
    if options.get("layer_norm_eps") is not None:
        # Hugging Face SegFormer uses 1e-5 throughout; TAO uses 1e-6 in blocks and stage norms.
        for module in network.modules():
            if isinstance(module, torch.nn.LayerNorm):
                module.eps = options["layer_norm_eps"]
    return network


def load_network(checkpoint, config, device):
    """(network on ``device``, load report) for ``checkpoint``, in the configured ``checkpoint_loading`` mode."""
    network = build_network(config)
    report = checkpoints.load(network, checkpoint, config.get("checkpoint_loading", "strict"))
    return network.to(device), report


def class_ids(config):
    """Evaluated class ids in output-channel order (the task vocabulary), or 0..num_classes-1."""
    ids = config.get("task_options", {}).get("class_ids")
    ids = list(range(config["num_classes"])) if ids is None else list(ids)
    if len(ids) != config["num_classes"]:
        raise ValueError("task_options.class_ids must list one class id per output channel")
    return ids
