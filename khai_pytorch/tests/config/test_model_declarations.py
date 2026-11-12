# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""The pytorch ``khai.config`` declaration lists the six model configurations it ships."""

from pathlib import Path

from khai.core.cv.catalog.reader import model_manifests, model_metadata
from khai.core.cv.config import specs
from khai_pytorch.config import CONFIG

MODELS = {
    "dinov3": "dinov3",
    "mask_grounding_dino": "mask-grounding-dino",
    "oneformer": "oneformer",
    "segformer": "segformer",
    "siglip2": "siglip2",
    "siglip2_pas": "siglip2-pas",
}

ROOT = Path(__file__).resolve().parents[2] / "config" / "models"


def test_the_declaration_points_at_the_models_package():
    """``khai.config`` publishes the pytorch spec and ``specs()`` returns it."""
    assert CONFIG.name == "pytorch"
    assert CONFIG.models == "khai_pytorch.config.models"
    assert CONFIG in specs()


def test_every_model_folder_declares_metadata_recipe_and_defaults(catalog_models):
    """Each of the six model folders ships ``catalog.yaml``, ``default_config.py`` and
    ``experiment.yaml``, and the reader composes a manifest for it.
    """
    assert set(catalog_models) == set(MODELS)
    manifests = model_manifests()
    assert set(manifests) == set(MODELS)
    for folder, model_id in MODELS.items():
        directory = ROOT / folder
        assert (directory / "catalog.yaml").is_file()
        assert (directory / "default_config.py").is_file()
        assert (directory / "experiment.yaml").is_file()
        assert catalog_models[folder]["id"] == model_id
        assert manifests[folder]["id"] == model_id
        assert manifests[folder]["defaults"]
        assert manifests[folder]["config_schema"]
