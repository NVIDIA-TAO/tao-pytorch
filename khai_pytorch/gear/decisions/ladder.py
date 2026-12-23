# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""The fit ladder: the decision points ``next_fit_action`` (component ``decide.fit.next-action``)
and ``student_precision`` (component ``decide.fit.student-precision``).

The ``fit`` step takes a model (the compressed teacher first, later the distilled student) down the
ladder, cheapest first: FP16 → INT8 PTQ → mixed precision → QKD. After each measured rung the rule
recommends the next action:

* the KPI and every deployment limit hold → ``stop`` (the rung fits)
* FP16 misses the KPI → ``stop`` (quantizing further only loses accuracy; the checker sends the model
  back)
* INT8 misses latency or memory → ``student`` (INT8 is the speed floor)
* otherwise → the next rung the plan allows; none left → ``student`` (or ``stop`` when the plan allows no
  student)

A rung is ``{action, metrics, measured}``: the rung's ``FitAction``, its task metrics and its
measurements on the target (``latency_ms``, ``memory_mb``). The answerer may answer another action
(``bound``): ``stop`` always, or a later rung / ``student`` the plan allows, never a rung already
measured. A student starts the same ladder at the rung its ``student_precision`` answer picks
(``first_rung``): FP (FP16, quantized further only when a limit is missed) or QKD.

The rules are pure: the plan's side of the ladder (``kpi``, ``allowed``) and the rungs measured so
far arrive in the input, the submitted answer with the call.
"""

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any

from khai.core.cv.api import kpi as M
from khai.core.cv.api import SCHEMA_VERSION
from khai.core.cv.api import fail
from khai.core.cv.api import SYSTEM_TASK
from khai.core.cv.api import Question, decided, pending
from khai.core.cv.api import json_schema
from khai.core.cv.api import ErrorCode

from khai_pytorch.gear.decisions.answers import (
    NextFitActionDecision,
    StudentPrecisionDecision,
)
from khai_pytorch.gear.names import FIT_RUNGS, FitAction

NEXT_ACTION_COMPONENT = "decide.fit.next-action"
NEXT_ACTION_POINT = "next_fit_action"
PRECISION_COMPONENT = "decide.fit.student-precision"
PRECISION_POINT = "student_precision"
RUNGS = FIT_RUNGS  # cheapest first
NEXT_ACTION_QUESTION = (
    "The fit ladder measured {measured}. Choose the next action ({actions}); the rule recommends "
    "{recommended}: {reason}."
)
PRECISION_QUESTION = (
    "Choose where the distilled student starts the fit ladder: FP (FP16, quantized further only if "
    "a limit is missed) or quantization-aware distillation (QKD). The workflow's setting is the "
    "recommendation."
)
ALLOWED = {
    "type": "array",
    "description": "The fit actions the plan allows (left out: every action).",
    "items": {"enum": list(FitAction.values())},
}
RUNG = {
    "type": "object",
    "description": "One measured rung: its action, its task metrics and its measurements on the "
    "target (latency_ms, memory_mb).",
    "required": ["action"],
    "properties": {
        "action": {"enum": list(FitAction.values())},
        "metrics": {"type": "object"},
        "measured": {"type": "object"},
    },
}
ADVICE_SCHEMA = {
    "type": "object",
    "description": "The action the ladder takes next (why: the decide result's reason).",
    "required": ["schema_version", "action"],
    "additionalProperties": False,
    "properties": {"schema_version": {"const": SCHEMA_VERSION}, "action": {"enum": list(FitAction.values())}},
}
NEXT_ACTION_INPUT = {
    "type": "object",
    "required": ["history", "kpi"],
    "additionalProperties": False,
    "properties": {
        "history": {"type": "array", "description": "The rungs measured so far, oldest first.", "items": RUNG},
        "kpi": {
            "type": "object",
            "description": "The plan's resolved KPI: objectives, in-task and system guards.",
            "required": ["objectives"],
        },
        "allowed": ALLOWED,
    },
}
PRECISION_INPUT = {
    "type": "object",
    "required": ["qkd"],
    "additionalProperties": False,
    "properties": {
        "qkd": {
            "type": "boolean",
            "description": "The workflow's qkd setting: the coded default of student_precision.",
        },
        "allowed": ALLOWED,
    },
}


@dataclass(frozen=True)
class Ladder:
    """The plan's side of the ladder: its resolved KPI (objectives, in-task and ``system`` guards) and
    the actions it allows (default: every ``FitAction``).
    """

    kpi: Mapping[str, Any]
    allowed: Sequence[FitAction] = tuple(FitAction)


@dataclass(frozen=True)
class Advice:
    """The recommended action and why."""

    action: FitAction
    reason: str


def _holds(ladder: Ladder, rung: Mapping[str, Any]) -> tuple[bool, bool]:
    """(KPI held, deployment limits held) on one measured rung."""
    task = ladder.kpi["objectives"][0]["task"]
    guards = [dict(guard, task=guard.get("task", task)) for guard in ladder.kpi.get("guards", ())]
    observed = {task: dict(rung.get("metrics", {})), SYSTEM_TASK: dict(rung.get("measured", {}))}
    in_task = [guard for guard in guards if guard["task"] != SYSTEM_TASK]
    kpi = M.meets(observed, {"objectives": ladder.kpi["objectives"], "guards": in_task})
    return kpi, M.guards_hold(observed, [guard for guard in guards if guard["task"] == SYSTEM_TASK])


def _after(ladder: Ladder, action: FitAction | None) -> Advice:
    """The first rung the plan allows after ``action`` (``None``: from the first rung), else
    ``student`` / ``stop``.
    """
    start = 0 if action is None else RUNGS.index(action) + 1
    for rung in RUNGS[start:]:
        if rung in ladder.allowed:
            return Advice(rung, f"the next allowed rung after {action.value if action else 'none'}")
    if FitAction.STUDENT in ladder.allowed:
        return Advice(FitAction.STUDENT, "no allowed rung left")
    return Advice(FitAction.STOP, "no allowed rung left and the plan allows no student")


def recommend(history: Sequence[Mapping[str, Any]], ladder: Ladder) -> Advice:
    """The next action after the rungs measured so far (``history``: one rung per entry, oldest
    first).
    """
    if not history:
        return _after(ladder, None)
    action = FitAction(history[-1]["action"])
    kpi, limits = _holds(ladder, history[-1])
    if kpi and limits:
        return Advice(FitAction.STOP, f"{action.value} meets the KPI and every deployment limit")
    if action == FitAction.FP16 and not kpi:
        return Advice(FitAction.STOP, "FP16 misses the KPI: quantizing only loses accuracy")
    if action == FitAction.INT8 and not limits:
        student = FitAction.STUDENT if FitAction.STUDENT in ladder.allowed else FitAction.STOP
        return Advice(student, "INT8 misses latency or memory: it is the speed floor")
    return _after(ladder, action)


def _measured(history: Sequence[Mapping[str, Any]]) -> list[int]:
    """The ladder positions of the rungs measured so far."""
    actions = [FitAction(rung["action"]) for rung in history]
    return [RUNGS.index(action) for action in actions if action in RUNGS]


def _open(history: Sequence[Mapping[str, Any]], ladder: Ladder) -> list[FitAction]:
    """The actions an answer may choose: ``stop``, or an allowed action later than every measured
    rung.
    """
    measured = _measured(history)

    def later(action: FitAction) -> bool:
        return action not in RUNGS or not measured or RUNGS.index(action) > max(measured)

    return [a for a in FitAction if a == FitAction.STOP or (a in ladder.allowed and later(a))]


def bound(history: Sequence[Mapping[str, Any]], ladder: Ladder, answer: Mapping[str, Any]) -> Advice:
    """An answer to ``next_fit_action`` (``NextFitActionDecision``), validated against the plan and
    the rungs measured: ``stop``, or an allowed action later than every measured rung (the answerer
    may skip a rung, never repeat one).
    """
    NextFitActionDecision.check(answer, "next_fit_action answer")
    action = FitAction(answer["action"])
    if action not in _open(history, ladder):
        fail(
            ErrorCode.INVALID_ARGUMENTS,
            f"next_fit_action answer {action.value} is not allowed after "
            f"{[RUNGS[index].value for index in _measured(history)]}",
            remediation="Answer stop or a later action among "
            f"{[allowed.value for allowed in ladder.allowed]}",
        )
    return Advice(action, answer.get("rationale") or "answered")


def first_rung(answer: Mapping[str, Any], ladder: Ladder) -> Advice:
    """Where a distilled student starts the ladder, from its ``student_precision`` answer
    (``StudentPrecisionDecision``; the coded default is the workflow's ``qkd`` setting): QKD, or FP16
    and then the ladder only if a limit is missed.
    """
    StudentPrecisionDecision.check(answer, "student_precision answer")
    wanted = FitAction.QKD if answer["qkd"] else FitAction.FP16
    if wanted not in ladder.allowed:
        fail(
            ErrorCode.INVALID_ARGUMENTS,
            f"student_precision chose {wanted.value}, which the plan does not allow",
            remediation=f"Allowed: {[allowed.value for allowed in ladder.allowed]}",
        )
    return Advice(
        wanted,
        "student precision: quantization-aware distillation"
        if answer["qkd"]
        else "student precision: FP",
    )


def _allowed(request: Mapping[str, Any]) -> tuple[FitAction, ...]:
    """The actions a decision's input allows (left out: every ``FitAction``)."""
    return tuple(FitAction(action) for action in request.get("allowed", FitAction.values()))


def _advised(advice: Advice) -> dict[str, Any]:
    """The decide result of an ``Advice``: the action, and the reason beside it."""
    return decided({"schema_version": SCHEMA_VERSION, "action": advice.action.value}, advice.reason)


def _next_action_question(history: Sequence[Mapping[str, Any]], ladder: Ladder) -> Question:
    """The ``next_fit_action`` question: the actions still open, with the rule's advice as the
    recommendation.
    """
    advice, actions = recommend(history, ladder), [action.value for action in _open(history, ladder)]
    schema = json_schema(NextFitActionDecision)
    schema["properties"]["action"] = {"enum": actions}
    text = NEXT_ACTION_QUESTION.format(
        measured=", ".join(str(rung["action"]) for rung in history) or "no rung yet",
        actions=", ".join(actions),
        recommended=advice.action.value,
        reason=advice.reason,
    )
    recommended = {"schema_version": SCHEMA_VERSION, "action": advice.action.value, "rationale": advice.reason}
    return Question(NEXT_ACTION_POINT, text, schema, recommended, {"history": list(history)})


def decide_next_action(call: Any) -> dict[str, Any]:
    """``decide.fit.next-action``: the submitted answer, bound to the plan and the measured rungs;
    else the question when the call may ask; else the rule's recommendation.
    """
    history = call.input["history"]
    ladder = Ladder(call.input["kpi"], _allowed(call.input))
    if call.answer is not None:
        return _advised(bound(history, ladder, call.answer))
    if call.ask:
        return pending(_next_action_question(history, ladder))
    return _advised(recommend(history, ladder))


def decide_student_precision(call: Any) -> dict[str, Any]:
    """``decide.fit.student-precision``: the rung the submitted answer starts the student at; else
    the question when the call may ask; else the rung of the workflow's ``qkd`` setting.
    """
    ladder = Ladder({}, _allowed(call.input))
    recommended = {"schema_version": SCHEMA_VERSION, "qkd": call.input["qkd"]}
    if call.answer is not None:
        return _advised(first_rung(call.answer, ladder))
    if call.ask:
        context = {"allowed": [action.value for action in ladder.allowed]}
        schema = json_schema(StudentPrecisionDecision)
        return pending(Question(PRECISION_POINT, PRECISION_QUESTION, schema, recommended, context))
    return _advised(first_rung(recommended, ladder))


__all__ = [
    "ADVICE_SCHEMA",
    "NEXT_ACTION_COMPONENT",
    "NEXT_ACTION_INPUT",
    "NEXT_ACTION_POINT",
    "PRECISION_COMPONENT",
    "PRECISION_INPUT",
    "PRECISION_POINT",
    "Advice",
    "Ladder",
    "bound",
    "decide_next_action",
    "decide_student_precision",
    "first_rung",
    "recommend",
]
