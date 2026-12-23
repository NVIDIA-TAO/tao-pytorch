# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""What an answer to each of the model gear's decision points may say: the models ``gear.yaml``'s
``answer`` schemas were generated from (``tests/gear/test_declarations.py`` compares them) and the
rules check a submitted answer against. tao-khai holds only what every answer carries (``Answer``).
"""

from typing import Literal

from khai.core.cv.api import Object, OpenDocument, Text, non_empty
from khai.core.cv.api import Answer

from khai_pytorch.gear.names import FitAction


class NextFitActionDecision(Answer):
    """The ``next_fit_action`` answer: the next rung of the fit ladder (``names.FitAction``)."""

    action: FitAction
    keep_fp16: list[Text] | None = None  # mixed precision: layers kept in FP16


class StudentPrecisionDecision(Answer):
    """The ``student_precision`` answer: distil in FP, or quantization-aware distillation (``qkd``)."""

    qkd: bool  # False: distil in FP, quantize only if latency is missed


class StudentShortfallDecision(Answer):
    """The ``student_shortfall`` answer: stop with the best student, or propose a plan revision."""

    action: Literal["stop_with_best", "propose_revision"]


class SearchSpaceDecision(Answer):
    """The ``search_space`` answer: a narrower search space inside the declared one."""

    space: Object


class StudentSpec(OpenDocument):
    """One student a ``students`` answer proposes: its ``spec``."""

    spec: Object


class StudentsDecision(Answer):
    """The ``students`` answer: the candidates to try next, inside the search space."""

    students: non_empty(StudentSpec)


class ParetoPickDecision(Answer):
    """The ``pareto_pick`` answer: which front member to keep (its guards must hold)."""

    chosen: Text


# decision point (a key of ``gear.yaml`` ``decisions``) -> the model of its answer
ANSWERS = {
    "next_fit_action": NextFitActionDecision,
    "search_space": SearchSpaceDecision,
    "students": StudentsDecision,
    "student_precision": StudentPrecisionDecision,
    "pareto_pick": ParetoPickDecision,
    "student_shortfall": StudentShortfallDecision,
}
