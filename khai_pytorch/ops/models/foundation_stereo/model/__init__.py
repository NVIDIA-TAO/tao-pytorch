# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""The stereo networks. Importing loads PyTorch."""
from typing import Any

from torch import nn

from khai_pytorch.ops.models.foundation_stereo.model.fast_foundation_stereo.fast_foundation_stereo import (
    FastFoundationStereo,
)
from khai_pytorch.ops.models.foundation_stereo.model.foundation_stereo.foundation_stereo import FoundationStereo
from khai_pytorch.ops.models.foundation_stereo.utils.attrdict import AttrDict

NETWORKS = {"foundation_stereo": FoundationStereo, "fast_foundation_stereo": FastFoundationStereo}


def build_network(name: str, config: dict[str, Any], export: bool = False) -> nn.Module:
    """The network name (a key of ``NETWORKS``) built from the experiment's ``model`` section, with random
    weights. ``export`` selects the graph-traceable attention.
    """
    return NETWORKS[name](AttrDict(config["model"]), export=export)


__all__ = ["NETWORKS", "FastFoundationStereo", "FoundationStereo", "build_network"]
