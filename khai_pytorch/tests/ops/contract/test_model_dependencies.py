# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Model extras must install the prerequisites declared by the shared catalog."""

from importlib.metadata import requires

import pytest
from khai.core.cv.defaults import load as load_defaults
from khai.op.loader import model_metadata
from packaging.requirements import Requirement
from packaging.utils import canonicalize_name


@pytest.mark.parametrize("extra, model_id", [
    ("vision", "dinov3"),
    ("vision", "fast-foundation-stereo"),
    ("vision", "foundation-stereo"),
    ("vision", "foundationpose"),
    ("mgd", "mask-grounding-dino"),
    ("vision", "oneformer"),
    ("vision", "segformer"),
    ("vision", "siglip2"),
    ("vision", "siglip2-pas"),
])
def test_model_extra_declares_catalog_dependencies(extra, model_id):
    """Check install metadata so preinstalled developer packages cannot hide omissions."""
    declared = set()
    for value in requires("khai-pytorch"):
        requirement = Requirement(value)
        if requirement.marker is None or requirement.marker.evaluate({"extra": extra}):
            declared.add(canonicalize_name(requirement.name))
    # the ops extra installs khai[op]: its base and op dependencies (numpy, ...) come with it
    for value in requires("khai"):
        requirement = Requirement(value)
        if requirement.marker is None or requirement.marker.evaluate({"extra": "op"}):
            declared.add(canonicalize_name(requirement.name))
    distributions = load_defaults()["packs"]["distributions"]
    modules = model_metadata()[model_id]["requirements"]["modules"]
    required = {canonicalize_name(distributions.get(module, module)) for module in modules}
    assert required <= declared, f"{model_id}: {extra} extra is missing {sorted(required - declared)}"
