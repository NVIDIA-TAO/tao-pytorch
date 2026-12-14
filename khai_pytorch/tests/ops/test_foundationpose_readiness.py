# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Check FoundationPose readiness for unavailable CUDA and the CPU software renderer."""
from pathlib import Path

import torch
from khai.op.cli import selfcheck

PACK = Path(__file__).resolve().parents[2] / "ops/models/foundationpose"


def test_default_cuda_readiness_reports_unavailable_device(monkeypatch):
    """Report a missing CUDA device as a blocker for the default training configuration."""
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    result = selfcheck(PACK, {})
    assert result["training_device"] == "cuda"
    assert not result["ready"]
    assert any("CUDA is unavailable" in blocker for blocker in result["blockers"])


def test_explicit_cpu_readiness_exercises_software_renderer():
    """Check that an explicit CPU configuration passes readiness with software rasterization."""
    result = selfcheck(PACK, {"device": "cpu"})
    assert result["ready"], result["blockers"]
    assert result["training_device"] == "cpu"
    assert result["rasterizer"] == "software"
