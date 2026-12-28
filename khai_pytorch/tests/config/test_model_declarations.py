# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""The pytorch ``ConfigSpec`` names the model configurations this repository ships;
siglip2-pas moved to khai, whose built-in declaration provides it."""

from pathlib import Path

from khai.core.cv.catalog.reader import model_manifests
from khai.core.cv.config import specs
from khai.core.cv.config.spec import BUILT_IN
from khai_pytorch.config import CONFIG

MODELS = {
    "dinov3": "dinov3",
    "fast_foundation_stereo": "fast-foundation-stereo",
    "foundation_stereo": "foundation-stereo",
    "foundationpose": "foundationpose",
    "mask_grounding_dino": "mask-grounding-dino",
    "oneformer": "oneformer",
    "segformer": "segformer",
    "siglip2": "siglip2",
}
BUILT_IN_MODELS = {"siglip2_pas": "siglip2-pas"}  # khai's own, not this repository's

ROOT = Path(__file__).resolve().parents[2] / "config" / "models"


def test_the_declaration_points_at_the_models_package():
    """The suites declare the pytorch spec (tests/conftest.py) beside khai's built-in one."""
    assert CONFIG.name == "pytorch"
    assert CONFIG.models == "khai_pytorch.config.models"
    assert specs() == (BUILT_IN, CONFIG)


def test_every_model_folder_declares_metadata_recipe_and_defaults(catalog_models):
    """Each model folder ships ``catalog.yaml``, ``default_config.py`` and
    ``experiment.yaml``, and the reader composes a manifest for it; siglip2-pas is no longer one
    of them.
    """
    assert set(catalog_models) == set(MODELS) | set(BUILT_IN_MODELS)
    manifests = model_manifests()
    assert set(manifests) == set(MODELS) | set(BUILT_IN_MODELS)
    assert not (ROOT / "siglip2_pas").exists()
    for folder, model_id in MODELS.items():
        directory = ROOT / folder
        assert (directory / "catalog.yaml").is_file()
        assert (directory / "default_config.py").is_file()
        assert (directory / "experiment.yaml").is_file()
        assert catalog_models[folder]["id"] == model_id
        assert manifests[folder]["id"] == model_id
        assert manifests[folder]["defaults"]
        assert manifests[folder]["config_schema"]
    for folder, model_id in BUILT_IN_MODELS.items():
        assert manifests[folder]["id"] == model_id
