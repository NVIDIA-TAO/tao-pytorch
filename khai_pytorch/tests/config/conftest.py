# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Fixtures for the configuration tests: the declared models through the catalog reader."""

import pytest

from khai.core.cv.catalog.reader import model_manifests, model_metadata


@pytest.fixture
def catalog_models():
    """The declared model entries by pack folder name."""
    return model_metadata()


@pytest.fixture
def catalog_manifests():
    """The declared model manifests composed from metadata and configuration recipes."""
    return model_manifests()
