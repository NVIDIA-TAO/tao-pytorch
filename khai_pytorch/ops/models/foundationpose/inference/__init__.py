# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Measured-geometry correction and symmetry-aware tracking for FoundationPose."""
from importlib import import_module

from khai_pytorch.ops.models.foundationpose.inference.config import FixConfig
from khai_pytorch.ops.models.foundationpose.inference.result import PoseResult
from khai_pytorch.ops.models.foundationpose.inference.symmetry import SymmetryGroup
from khai_pytorch.ops.models.foundationpose.inference.temporal import vote_static

__all__ = ["FixConfig", "FixedFoundationPose", "PoseResult", "SymmetryCard", "SymmetryGroup", "build_card", "vote_static"]

_EXPORT_MODULES = {
    "FixedFoundationPose": "khai_pytorch.ops.models.foundationpose.inference.estimator",
    "SymmetryCard": "khai_pytorch.ops.models.foundationpose.inference.symcard",
    "build_card": "khai_pytorch.ops.models.foundationpose.inference.symcard",
}


def __dir__():
    """Include the public CAD and estimator APIs before their modules are loaded."""
    return sorted(set(globals()) | set(__all__))


def __getattr__(name):
    """Load SciPy for CAD analysis and PyTorch for pose estimation only when requested."""
    if name not in _EXPORT_MODULES:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    value = getattr(import_module(_EXPORT_MODULES[name]), name)
    globals()[name] = value
    return value
