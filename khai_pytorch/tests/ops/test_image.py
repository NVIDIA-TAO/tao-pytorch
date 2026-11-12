# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""The image: its Dockerfile sets every operation-image label khai names (a Dockerfile cannot
import them)."""
import re
from pathlib import Path

from khai.core.cv.container import Label

DOCKERFILE = Path(__file__).resolve().parents[2] / "docker" / "Dockerfile"


def test_the_dockerfile_sets_every_image_label_and_no_other():
    labels = set(re.findall(r"(ai\.nvidia\.khai\.[\w.-]+)=", DOCKERFILE.read_text()))
    assert labels == set(Label.values())
