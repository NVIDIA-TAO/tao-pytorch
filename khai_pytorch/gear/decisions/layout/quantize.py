# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""The layout of the ``quantize`` step (component ``model.quantize.layout``), a pure rule: one
Job of ``student.quantize`` on the chosen student, to the option ``precision``; the student slot
then reads the quantized checkpoint.

A ``build`` template cannot say it, so it is code: the request names its calibration dataset and
that dataset's role for a precision that calibrates (INT8, FP8) and neither for one that does
not (FP16) — ``QuantizeRequest`` refuses a request that does otherwise — and a build entry's
``when`` has no comparison.

It reads the option ``precision`` and no plan state, and sets no gear state.
"""

from collections.abc import Mapping
from typing import Any

from khai.core.cv.api import SCHEMA_VERSION
from khai.core.cv.api import decided
from khai.core.cv.api import CALIBRATED_PRECISIONS
from khai.core.cv.api import QuantizedPrecision

from khai_pytorch.gear.decisions.layout.shape import (
    Members,
    input_schema,
    laid_out,
    output_schema,
    step_of,
)

COMPONENT = "model.quantize.layout"
QUANTIZER = "student.quantize"  # this image's component that quantizes a checkpoint
STUDENT = "student"  # the slot of the chosen student: read, then given the quantized checkpoint
_PRECISION = {"type": "string", "enum": list(QuantizedPrecision.values())}
INPUT = input_schema(Members({"precision": _PRECISION}), Members())
OUTPUT = output_schema({})


def _calibration(precision: str) -> dict[str, Any]:
    """The request's calibration fields: the dataset of the ``calibrate_on`` role and that role
    for a precision that calibrates, none for one that does not.
    """
    if precision not in CALIBRATED_PRECISIONS:
        return {}
    role = {"$option": "calibrate_on"}
    return {"calibration": {"$dataset": role}, "calibration_role": role}


def layout_quantize(request: Mapping[str, Any]) -> dict[str, Any]:
    """One ``quantize`` step: the quantizer's Job on the student slot's checkpoint of the bound
    model; the student slot reads the quantized checkpoint.
    """
    step = step_of(request)
    body = {
        "schema_version": SCHEMA_VERSION,
        "model": {"$binding": "model"},
        "pack": {"$binding": "pack"},
        "config": {"$binding": "config"},
        "checkpoint": {"$slot": STUDENT},
        "precision": {"$option": "precision"},
        **_calibration(step.options["precision"]),
    }
    entry = {"component": QUANTIZER, "request": body, "give": {STUDENT: ["checkpoint"]}}
    return laid_out([entry], {})


def decide_quantize(call: Any) -> dict[str, Any]:
    """``model.quantize.layout`` as a decision (the rule never asks)."""
    layout = layout_quantize(call.input)
    calibrated = "calibration" in layout["build"][0]["request"]
    return decided(layout, "the quantize Job, " + ("calibrated on a role" if calibrated else "not calibrated"))


__all__ = ["COMPONENT", "INPUT", "OUTPUT", "decide_quantize", "layout_quantize"]
