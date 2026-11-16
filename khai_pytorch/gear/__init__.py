# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Model gear: the compression steps and the fit-ladder / NAS decisions."""

from khai.core.cv.vocab import DecisionPoint, Gear

from khai_pytorch.gear.decisions.ladder import first_rung, recommend
from khai_pytorch.gear.decisions.nas import register_model_gear
from khai_pytorch.gear.decisions.nas.pareto import choose, shortfall
from khai_pytorch.gear.decisions.nas.space import catalog_candidates
from khai_pytorch.gear.decisions.nas.strategies import propose
from khai_pytorch.gear.steps import (
    distill,
    export,
    fit,
    keep_pareto,
    quantize,
    search_student,
)

GEAR = Gear.MODEL_GEAR
STEPS = {
    "fit": fit,
    "search_student": search_student,
    "distill": distill,
    "keep_pareto": keep_pareto,
    "quantize": quantize,
    "export": export,
}
PREPARE = {}
DEFAULTS = {
    DecisionPoint.NEXT_FIT_ACTION: recommend,
    DecisionPoint.STUDENT_PRECISION: first_rung,
    DecisionPoint.SEARCH_SPACE: catalog_candidates,
    DecisionPoint.STUDENTS: propose,
    DecisionPoint.PARETO_PICK: choose,
    DecisionPoint.STUDENT_SHORTFALL: shortfall,
}


def register(registry) -> None:
    """Register the model gear's in-process decision components (the NAS controller)."""
    register_model_gear(registry)


__all__ = ["DEFAULTS", "GEAR", "PREPARE", "STEPS", "register"]
