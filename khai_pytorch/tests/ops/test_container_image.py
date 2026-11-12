# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""The PyTorch container image (needs the Docker daemon and the built image): ``describe`` reports the
model and data stacks and their operations, the entrypoint's user is not root and the five mount points
exist. Skipped without Docker or the image."""
import json
import os
import shutil
import subprocess

import pytest

IMAGE = os.environ.get("KHAI_PYTORCH_IMAGE", "khai-pytorch:dev")


def _has_docker():
    if shutil.which("docker") is None:
        return False
    return subprocess.run(["docker", "image", "inspect", IMAGE], capture_output=True).returncode == 0


pytestmark = [pytest.mark.integration, pytest.mark.docker,
              pytest.mark.skipif(not _has_docker(), reason="no Docker daemon or the image is not built")]


def test_the_image_describes_the_model_and_data_stacks_as_a_nonroot_user_with_its_mounts():
    run = subprocess.run(["docker", "run", "--rm", IMAGE, "describe"],
                         check=True, capture_output=True, text=True)
    document = json.loads(run.stdout)
    assert set(document["capabilities"]["stacks"]) == {"model", "data"}
    assert document["capabilities"]["models"], "the model pack list is empty"
    whoami = subprocess.run(["docker", "run", "--rm", "--entrypoint", "whoami", IMAGE],
                            check=True, capture_output=True, text=True)
    assert whoami.stdout.strip() != "root"
    mounts = subprocess.run(["docker", "run", "--rm", "--entrypoint", "ls", IMAGE, "/khai"],
                            check=True, capture_output=True, text=True)
    assert {"jobs", "data", "models", "cache", "sealed"} <= set(mounts.stdout.split())
