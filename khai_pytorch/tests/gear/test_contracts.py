# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""``khai_pytorch.contracts``: the request and result classes of the components this image runs
for the model gear. tao-khai holds none of them; the rules and the ops both read them here, so the
module imports ``khai.core`` and pydantic only."""

import ast
import sys
from pathlib import Path

import pytest
from khai.core.cv.schema.components import DeploymentCheck, GearRequest
from khai.core.cv.validation import json_schema
from khai.core.validation import validate_json
from khai_pytorch import contracts
from khai_pytorch.contracts import Quantized, QuantizeRequest

SOURCE = Path(contracts.__file__)
SHA, QSHA = "a" * 64, "b" * 64
REF = {"uri": "cache://x", "sha256": SHA, "schema": "model-checkpoint"}
QREF = {"uri": "cache://q", "sha256": QSHA, "schema": "model-checkpoint-quantized"}
DATA = {"uri": "cache://d", "sha256": "c" * 64, "schema": "khai.dataset.v1"}
CALIBRATION = {"dataset": "c" * 64, "role": "calibration", "samples": 512, "algorithm": "max"}


def test_a_quantize_request_calibrates_int8_and_fp8_only():
    base = {"schema_version": 1, "model": "siglip2-pas", "pack": "", "config": {}, "checkpoint": REF}
    calibrated = {**base, "precision": "int8", "calibration": DATA, "calibration_role": "calibration"}
    QuantizeRequest.check(calibrated)
    validate_json(calibrated, contracts.schemas(contracts.QUANTIZER)[0])
    QuantizeRequest.check({**base, "precision": "fp16"})
    with pytest.raises(ValueError, match="needs calibration"):
        QuantizeRequest.check({**base, "precision": "fp8"})
    with pytest.raises(ValueError, match="not calibrated"):
        QuantizeRequest.check({**calibrated, "precision": "fp16"})


def test_a_quantized_result_reports_its_calibration_exactly_for_int8_and_fp8():
    result = {
        "schema_version": 1,
        "checkpoint": QREF,
        "precision": "int8",
        "method": "ptq_int8",
        "excluded": ["text_model.*"],
        "calibration": CALIBRATION,
        "provenance": {},
    }
    Quantized.check(result)
    validate_json(result, contracts.schemas(contracts.QUANTIZER)[1])
    with pytest.raises(ValueError, match="calibration"):
        Quantized.check({**result, "calibration": None})
    with pytest.raises(ValueError, match="calibration"):
        Quantized.check({**result, "precision": "fp16", "method": "ptq_fp16"})


def test_every_kind_has_a_request_and_a_result_schema():
    """The open request and the result of a measure Job are tao-khai's: two images read them."""
    assert set(contracts.CONTRACTS) == {
        "checkpoint-measurer", "student-searcher", "distiller", "student-evaluator", "pareto-selector",
        "quantizer",
    }
    for kind in contracts.CONTRACTS:
        request, result = contracts.schemas(kind)
        assert request["type"] == result["type"] == "object", kind
    assert contracts.schemas(contracts.CHECKPOINT_MEASURER) == (
        json_schema(GearRequest), json_schema(DeploymentCheck)
    )
    first, again = contracts.schemas(contracts.QUANTIZER), contracts.schemas(contracts.QUANTIZER)
    first[0]["properties"].clear()
    assert again[0]["properties"]  # a fresh copy each time


def test_a_kind_without_a_contract_is_refused_naming_it():
    with pytest.raises(ValueError, match="No contract for component kind 'compiler'"):
        contracts.schemas("compiler")


def test_the_contracts_import_khai_core_and_pydantic_only():
    """The rules (no ops) and the ops (no rules) both import this module."""
    allowed = ("khai.core", "pydantic")
    imported = []
    for node in ast.walk(ast.parse(SOURCE.read_text())):
        if isinstance(node, ast.Import):
            imported += [alias.name for alias in node.names]
        elif isinstance(node, ast.ImportFrom) and node.module:
            imported.append(node.module)
    outside = [
        name for name in imported
        if not any(name == prefix or name.startswith(prefix + ".") for prefix in allowed)
        and name.split(".")[0] not in sys.stdlib_module_names
    ]
    assert outside == []
