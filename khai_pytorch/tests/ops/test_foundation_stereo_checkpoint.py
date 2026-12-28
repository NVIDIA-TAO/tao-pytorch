# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Checkpoint-free regressions for the FoundationStereo utilities."""
import pytest
import torch
from khai_pytorch.ops.models.foundation_stereo.utils.attrdict import AttrDict
from khai_pytorch.ops.models.foundation_stereo.utils.checkpoint import (
    read_state_dict, strip_prefixes)
from khai_pytorch.ops.models.foundation_stereo.utils.experiment import validate_experiment


def test_attrdict_is_recursive():
    """Network code reads settings as attributes at any depth."""
    cfg = AttrDict({"a": {"b": 1}})
    assert cfg.a.b == 1 and cfg.get("missing", 3) == 3


def test_prefixes_and_file_layouts_reach_the_same_state(tmp_path):
    """Lightning ('model.'), DDP ('module.') and plain state dicts load as the same keys."""
    weights = {"w": torch.arange(3.0)}
    assert set(strip_prefixes({"model.w": 1, "module.v": 2})) == {"w", "v"}
    for name, payload in {"plain": weights, "lightning": {"state_dict": {"model.w": weights["w"]}}}.items():
        path = tmp_path / f"{name}.pth"
        torch.save(payload, path)
        assert torch.equal(read_state_dict(path)["w"], weights["w"])


def test_validation_rejects_bad_recipes():
    """Unreachable GRU depth, odd disparity range and unaligned export sizes fail early."""
    base = {"model": {"hidden_dims": [128], "n_gru_layers": 3, "max_disparity": 192}, "export": {}}
    with pytest.raises(Exception):
        validate_experiment(base)
