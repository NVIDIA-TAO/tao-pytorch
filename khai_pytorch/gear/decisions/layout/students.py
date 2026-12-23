# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""The layouts of the student search's steps, pure rules: ``search_student`` (component
``model.search_student.layout``), ``student_eval`` (``model.student_eval.layout``; the step is declared by the
gear's deploy image, its layout answered here, in the gear's home image) and ``keep_pareto``
(``model.keep_pareto.layout``).

A ``build`` template cannot say them, so they are code:

* ``search_student`` checks the space's search method before it lays anything out
  (``experimental_space`` / ``not_implemented``), and sends the teacher's ``family`` when the
  binding carries one (the catalog candidates of a space that names none).
* ``student_eval`` appends its scores to the gear's ``search_history`` only when it scores the
  round's students (``of: students``).
* ``keep_pareto`` sends the search history without its last entry: the round's own scores, which
  ``student_eval`` appended, arrive as ``scores``.

``search_history`` is the gear's state (``gear.yaml`` ``state:``): one reference per search round
to that round's scores, unset until the first round is scored. None of the three sets gear state
through the decision: ``student_eval`` grows the list with the entry's ``record``.

They also read: the gear's default ``student_id_chars`` (``state.defaults``) and the binding fact
``family`` (``search_student``); the option ``of`` (``student_eval``).
"""

from collections.abc import Mapping
from typing import Any

from khai.core.cv.api import SCHEMA_VERSION
from khai.core.cv.api import decided

from khai_pytorch.gear.decisions.layout.shape import (
    Members,
    input_schema,
    laid_out,
    output_schema,
    step_of,
)
from khai_pytorch.gear.decisions.nas.components import (
    PARETO_COMPONENT,
    SEARCH_COMPONENT,
)
from khai_pytorch.gear.decisions.nas.space import check_method
from khai_pytorch.gear.names import StopCause

SEARCH_LAYOUT = "model.search_student.layout"
EVAL_LAYOUT = "model.student_eval.layout"
PARETO_LAYOUT = "model.keep_pareto.layout"
EVALUATOR = "student.evaluate"  # this image's component that scores students where they deploy
HISTORY = "search_history"  # gear state: each search round's scores
STUDENTS = "students"  # the slot of the round's students, and option ``of``'s value for it
CONVERGED = StopCause.PARETO_CONVERGED  # the stop cause of a front that stopped improving
_NAME = {"type": "string", "minLength": 1}
_DEFAULTS = {
    "type": "object",
    "description": "The gear's defaults (gear.yaml defaults, a site override applied).",
    "required": ["student_id_chars"],
    "properties": {"student_id_chars": {"type": "integer", "minimum": 1}},
}
_BINDING = {
    "type": "object",
    "description": "The model binding; family is the teacher's family from the model catalog, in "
    "the order to try (its variants, smallest first, then the other models of its family).",
    "properties": {"family": {"type": "array", "items": _NAME}},
}
_HISTORY = {
    "type": ["array", "null"],
    "description": "One reference per search round to its scores; unset before the first.",
}
SEARCH_INPUT = input_schema(
    Members({"space": {"type": "object", "required": ["method"]}}),
    Members({"defaults": _DEFAULTS}, {"binding": _BINDING, HISTORY: _HISTORY}),
)
EVAL_INPUT = input_schema(Members({"of": _NAME}), Members())
PARETO_INPUT = input_schema(Members(), Members(optional={HISTORY: _HISTORY}))
OUTPUT = output_schema({})


def layout_search_student(request: Mapping[str, Any]) -> dict[str, Any]:
    """One ``search_student`` step: the search's Job on the teacher (the checkpoint slot) in the
    configured space, given the scores of the earlier rounds; the students slot reads its
    proposal. The space's method is checked first.
    """
    step = step_of(request)
    check_method(step.options["space"])
    body = {
        "schema_version": SCHEMA_VERSION,
        "model": {"$binding": "model"},
        "base": {"$slot": "checkpoint"},
        "space": {"$option": "space"},
        "candidates": {"$option": "candidates"},
        "id_chars": step.state["defaults"]["student_id_chars"],
        "strategy": {"$option": "strategy"},
        "history": {"$state": HISTORY} if step.state.get(HISTORY) else [],
    }
    family = (step.state.get("binding") or {}).get("family")
    if family:
        body["family"] = list(family)
    entry = {"component": SEARCH_COMPONENT, "request": body, "give": {STUDENTS: [STUDENTS]}}
    return laid_out([entry], {})


def layout_student_eval(request: Mapping[str, Any]) -> dict[str, Any]:
    """One ``student_eval`` step: the Job that scores the students or student of the ``of`` slot
    on a role against the KPI, where they deploy; the scores slot reads them, and a search round's
    scores join ``search_history``.
    """
    step = step_of(request)
    of = step.options["of"]
    body = {
        "schema_version": SCHEMA_VERSION,
        "model": {"$binding": "model"},
        of: {"$slot": of},
        "dataset": {"$dataset": {"$option": "role"}},
        "dataset_role": {"$option": "role"},
        "deployment": {"$option": "deployment"},
        "kpi": {"$state": "kpi"},
        "scoring": {"$state": "scoring"},
    }
    entry = {"component": EVALUATOR, "request": body, "give": {"scores": ["scores"]}}
    if of == STUDENTS:
        entry["record"] = {HISTORY: ["scores"]}
    return laid_out([entry], {})


def layout_keep_pareto(request: Mapping[str, Any]) -> dict[str, Any]:
    """One ``keep_pareto`` step: the pick's Job on the round's scores and the earlier rounds'
    (``search_history`` without its last entry); the student slot reads the pick, and the rounds
    stop once the front stops improving.
    """
    step = step_of(request)
    earlier = max(len(step.state.get(HISTORY) or ()) - 1, 0)
    body = {
        "schema_version": SCHEMA_VERSION,
        "scores": {"$slot": "scores"},
        "history": [{"$state": HISTORY, "path": [index]} for index in range(earlier)],
        "kpi": {"$state": "kpi"},
        "patience": {"$option": "patience"},
    }
    entry = {
        "component": PARETO_COMPONENT,
        "request": body,
        "stop_if": [{"path": ["improved"], "equals": False, "cause": CONVERGED}],
        "give": {"student": ["student"]},
    }
    return laid_out([entry], {})


def decide_search_student(call: Any) -> dict[str, Any]:
    """``model.search_student.layout`` as a decision (the rule never asks)."""
    return decided(layout_search_student(call.input), "the student search's Job")


def decide_student_eval(call: Any) -> dict[str, Any]:
    """``model.student_eval.layout`` as a decision (the rule never asks)."""
    layout = layout_student_eval(call.input)
    recorded = "record" in layout["build"][0]
    return decided(layout, "the scoring Job" + (", its scores kept in the search history" if recorded else ""))


def decide_keep_pareto(call: Any) -> dict[str, Any]:
    """``model.keep_pareto.layout`` as a decision (the rule never asks)."""
    layout = layout_keep_pareto(call.input)
    rounds = len(layout["build"][0]["request"]["history"])
    return decided(layout, f"the pick's Job over this round's scores and {rounds} earlier rounds")


__all__ = [
    "EVAL_INPUT",
    "EVAL_LAYOUT",
    "OUTPUT",
    "PARETO_INPUT",
    "PARETO_LAYOUT",
    "SEARCH_INPUT",
    "SEARCH_LAYOUT",
    "decide_keep_pareto",
    "decide_search_student",
    "decide_student_eval",
    "layout_keep_pareto",
    "layout_search_student",
    "layout_student_eval",
]
