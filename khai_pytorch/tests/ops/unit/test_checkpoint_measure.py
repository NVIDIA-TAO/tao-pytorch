# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Guard eligibility of a checkpoint timer using CPU-only synthetic timings."""

from types import SimpleNamespace

import pytest
from khai_pytorch.ops.methods.measure import local_gpu


@pytest.mark.parametrize(
    ("target", "holds"),
    [
        ({"device": "cpu"}, True),
        ({"device": "H100"}, False),
        ({"device": "cpu", "precision": "int8"}, False),
    ],
)
def test_checkpoint_estimates_cannot_satisfy_a_guard(monkeypatch, target, holds):
    pack = SimpleNamespace(
        config={"device": "cpu"},
        manifest={"data_format": "sample"},
        load=lambda path: None,
    )
    monkeypatch.setattr(local_gpu, "open_pack", lambda request: pack)
    monkeypatch.setattr(local_gpu, "samples", lambda *args: None)
    monkeypatch.setattr(local_gpu, "_cuda", lambda: None)
    monkeypatch.setattr(local_gpu, "_timed", lambda *args: [0.001])
    context = SimpleNamespace(artifacts=SimpleNamespace(path=lambda ref: "weights"))
    request = {
        "deployment": target,
        "checkpoint": {},
        "dataset": {},
        "dataset_role": "proxy",
        "guards": [{"task": "system", "metric": "latency_ms", "max": 10}],
    }
    result = local_gpu.LocalGpu(dict(local_gpu.LocalGpu.defaults)).run(request, context)
    assert result["holds"] is holds
    assert result["target"]["estimated"] is (not holds)
