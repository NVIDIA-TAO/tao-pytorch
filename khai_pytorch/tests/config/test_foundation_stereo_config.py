# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""FoundationStereo and Fast FoundationStereo catalog entries and recipes."""

import pytest
from khai.core.cv.catalog.reader import model_manifests
from khai.core.cv.config import load_model

OPERATIONS = ["predict", "evaluate", "analyze", "infer", "export"]


@pytest.mark.parametrize("model_id, key", [("foundation-stereo", "foundation_stereo"),
                                           ("fast-foundation-stereo", "fast_foundation_stereo")])
def test_catalog_entry_is_inference_only_stereo(model_id, key):
    """Both entries serve depth.stereo.v1 and declare no train operation."""
    manifest = model_manifests()[key]
    assert manifest["id"] == model_id
    assert manifest["tasks"] == ["depth.stereo.v1"]
    assert manifest["data_format"] == "stereo.disparity"
    assert "train" not in manifest["operations"]
    assert set(OPERATIONS) >= set(manifest["operations"])


def test_recipes_differ_by_network():
    """The fast variant keeps one GRU level and a smaller range; the base has the full recipe."""
    base = load_model("foundation-stereo")["model"]
    fast = load_model("fast-foundation-stereo")["model"]
    assert (base["hidden_dims"], base["max_disparity"], base["valid_iters"]) == ([128, 128, 128], 416, 22)
    assert (fast["hidden_dims"], fast["max_disparity"], fast["valid_iters"]) == ([128], 192, 8)
    assert "gru_hidden" in fast and "gru_hidden" not in base


@pytest.mark.parametrize("override", [{"model": {"encoder": "vitg"}}, {"export": {"input_height": 500}},
                                      {"model": {"foo": 1}}])
def test_invalid_overrides_are_rejected(override):
    """Unknown keys and values outside the declared domain fail validation."""
    with pytest.raises(Exception):
        load_model("foundation-stereo", override)
