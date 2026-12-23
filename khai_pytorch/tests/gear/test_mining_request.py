# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""``ImageMiningRequest`` (``khai_pytorch.contracts``): the staged pool and failure seeds a model's
mining script reads."""
from khai_pytorch.contracts import ImageMiningRequest


def test_a_staged_image_request_keeps_its_paths_as_json():
    request = ImageMiningRequest.parse(
        {
            "schema_version": 1,
            "pool": [{"identity": {"sample_id": "a"}, "path": "/staged/a.png"}],
            "failure_queries": [],
        }
    )
    assert request.model_dump(mode="json")["pool"][0]["path"] == "/staged/a.png"
