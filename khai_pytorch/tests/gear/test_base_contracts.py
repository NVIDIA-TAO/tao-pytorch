# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""The model's train contract validates exactly one source, in Python and in its declaration."""

import pytest
from khai.core.cv.validation import json_schema
from khai.core.validation import validate_json
from khai_pytorch.contracts import TrainRequest

REF = {"uri": "cache://x", "sha256": "a" * 64, "schema": "dataset"}
BASE = {"schema_version": 1, "checkpoint": REF, "validation": REF}
SELECTION = {
    "schema_version": 1, "count": 1, "sample_ids": ["s1"], "pool": REF,
    "training_manifest": REF, "provenance": {},
}


@pytest.mark.parametrize("source", [{"training": REF}, {"pool": REF, "selection": SELECTION}])
def test_training_accepts_either_source(source):
    TrainRequest.check({**BASE, **source})
    validate_json({**BASE, **source}, json_schema(TrainRequest))


@pytest.mark.parametrize("source", [
    {}, {"pool": REF}, {"selection": SELECTION}, {"training": REF, "pool": REF},
    {"training": REF, "pool": REF, "selection": SELECTION},
])
def test_training_rejects_partial_or_multiple_sources(source):
    with pytest.raises(ValueError):
        TrainRequest.check({**BASE, **source})
    with pytest.raises(ValueError):
        validate_json({**BASE, **source}, json_schema(TrainRequest))
