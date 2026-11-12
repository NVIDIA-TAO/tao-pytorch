# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""The fit ladder: the coded recommendation of the decision points ``next_fit_action`` and
``student_precision``.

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
measurements on the target (``latency_ms``, ``memory_mb``). Astra may answer another action (``bound``):
``stop`` always, or a later rung / ``student`` the plan allows, never a rung already measured. A student
starts the same ladder at the rung its ``student_precision`` answer picks (``first_rung``): FP (FP16,
quantized further only when a limit is missed) or QKD.
"""

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any

from khai.core.cv import kpi as M
from khai.core.cv.kpi import SYSTEM_TASK
from khai.core.cv.schema.decisions import NextFitActionDecision, StudentPrecisionDecision
from khai.core.cv.vocab import ErrorCode, FitAction

from khai.harness.cv.errors import fail

RUNGS = (FitAction.FP16, FitAction.INT8, FitAction.MIXED_PRECISION, FitAction.QKD)  # cheapest first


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


def _holds(ladder, rung):
    """(KPI held, deployment limits held) on one measured rung."""
    task = ladder.kpi["objectives"][0]["task"]
    guards = [dict(guard, task=guard.get("task", task)) for guard in ladder.kpi.get("guards", ())]
    observed = {task: dict(rung.get("metrics", {})), SYSTEM_TASK: dict(rung.get("measured", {}))}
    in_task = [guard for guard in guards if guard["task"] != SYSTEM_TASK]
    kpi = M.meets(observed, {"objectives": ladder.kpi["objectives"], "guards": in_task})
    return kpi, M.guards_hold(observed, [guard for guard in guards if guard["task"] == SYSTEM_TASK])


def _after(ladder, action):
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


def bound(history: Sequence[Mapping[str, Any]], ladder: Ladder, answer: Mapping[str, Any]) -> Advice:
    """An answer to ``next_fit_action`` (``NextFitActionDecision``), validated against the plan and
    the rungs measured: ``stop``, or an allowed action later than every measured rung (Astra may skip
    a rung, never repeat one).
    """
    NextFitActionDecision.check(answer, "next_fit_action answer")
    action = FitAction(answer["action"])
    measured = [
        RUNGS.index(FitAction(rung["action"])) for rung in history if FitAction(rung["action"]) in RUNGS
    ]
    later = action not in RUNGS or not measured or RUNGS.index(action) > max(measured)
    if action != FitAction.STOP and (action not in ladder.allowed or not later):
        fail(
            ErrorCode.INVALID_ARGUMENTS,
            f"next_fit_action answer {action.value} is not allowed after "
            f"{[RUNGS[index].value for index in measured]}",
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
