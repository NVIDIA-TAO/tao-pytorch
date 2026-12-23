# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""The exporter's ``export.json`` dims: a static batch is its own range, a dynamic one the configured profile."""

from types import SimpleNamespace

from khai_pytorch.ops.components.exporter import BATCH, DEFAULTS, _dimensions, _Tensors


def test_a_dynamic_batch_exports_the_configured_profile():
    assert _dimensions({**DEFAULTS, "batch_size": -1}) == {BATCH: {"min": 1, "opt": 8, "max": 32}}


def test_a_configured_profile_replaces_the_default():
    options = {**DEFAULTS, "batch_size": -1, "dimensions": {BATCH: {"min": 2, "opt": 4, "max": 16}}}
    assert _dimensions(options) == {BATCH: {"min": 2, "opt": 4, "max": 16}}


def test_a_static_batch_size_names_no_dimension():
    """A fixed-size export's shapes are ints: it lists no ``dimensions`` entry."""
    assert _dimensions({**DEFAULTS, "batch_size": 4}) == {}


def test_the_batch_axis_is_named_on_a_dynamic_export():
    """``export.json`` names every dim ``dimensions`` bounds: a dynamic batch axis as ``batch``."""
    tensors = _Tensors({}, {"image": {0: BATCH}})
    tensor = SimpleNamespace(shape=(4, 3, 8, 8), dtype="torch.float32")
    [described] = tensors.describe(("image",), (tensor,))
    assert described["shape"] == [BATCH, 3, 8, 8]
