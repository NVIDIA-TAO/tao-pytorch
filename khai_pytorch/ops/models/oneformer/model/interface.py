# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""KHAI entry points into the network: build from configuration, load checkpoints, map class ids."""
from khai_pytorch.ops.models.oneformer.utils import checkpoint as checkpoints
from khai_pytorch.ops.models.oneformer.utils.config import AttrDict
from khai_pytorch.ops.models.oneformer.model.oneformer import OneFormerModel


def network_config(config):
    """The TAO-shaped ``cfg`` the ported modules read (``cfg.model.*``, ``cfg.dataset.*``)."""
    return AttrDict({"model": config["model"], "dataset": config["dataset"]})


def build_network(config):
    """``OneFormerModel`` built from the pack configuration (``network_config``), with fresh weights."""
    return OneFormerModel(network_config(config))


def load_network(checkpoint, config, device):
    """(network on ``device``, load report, criterion state saved with the checkpoint or {}), loaded in the
    configured ``checkpoint_loading`` mode (``strict`` by default).
    """
    network = build_network(config)
    report, criterion = checkpoints.load(network, checkpoint, config.get("checkpoint_loading", "strict"))
    return network.to(device), report, criterion


def class_ids(config):
    """Evaluated class ids in output-channel order (the task vocabulary), or 0..num_classes-1."""
    count = config["model"]["sem_seg_head"]["num_classes"]
    ids = config.get("task_options", {}).get("class_ids")
    ids = list(range(count)) if ids is None else list(ids)
    if len(ids) != count:
        raise ValueError("task_options.class_ids must list one class id per output channel")
    return ids
