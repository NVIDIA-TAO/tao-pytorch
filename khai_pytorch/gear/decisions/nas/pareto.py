# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""The student score: guards first (latency, memory on the target device), then the KPI.

A student is ``{id, metrics: {task: {metric: value}}, measured: {latency_ms, memory_mb}, checkpoint?}``.
Guards are the KPI's ``guards`` (``khai.core.cv.kpi``), read against the task metrics plus
``SYSTEM_TASK`` = the measurements.
"""

import math
from typing import get_args

from khai.core.cv.api import kpi as M
from khai.core.cv.api import SYSTEM_TASK, Direction
from khai.core.cv.api import Measurement

from khai_pytorch.gear.decisions.answers import StudentShortfallDecision

LATENCY = Measurement.LATENCY_MS.value  # the Pareto front's cost axis


def scored(student, kpi):
    """The student with ``guards_hold`` set: whether its metrics and measurements hold every KPI
    guard.
    """
    observed = {**student.get("metrics", {}), SYSTEM_TASK: student.get("measured", {})}
    return {**student, "guards_hold": M.guards_hold(observed, (kpi or {}).get("guards"))}


def _primary(student, kpi):
    """The student's value of the KPI's first objective, negated when minimized so larger is better;
    ``None`` when the student does not report it.
    """
    goal = M.normalize(kpi)["objectives"][0]
    value = student["metrics"].get(goal["task"], {}).get(goal["metric"])
    return (
        None
        if value is None
        else (value if goal.get("direction", Direction.MAXIMIZE) == Direction.MAXIMIZE else -value)
    )


def pareto_front(students, kpi):
    """Ids of the guard-holding students no other one beats on both the first objective and latency."""
    holders = [
        s
        for s in (scored(s, kpi) for s in students)
        if s["guards_hold"] and _primary(s, kpi) is not None
    ]
    front = []
    for s in holders:
        a, la = _primary(s, kpi), s["measured"].get(LATENCY, math.inf)
        dominated = any(
            _primary(o, kpi) >= a
            and o["measured"].get(LATENCY, math.inf) <= la
            and (_primary(o, kpi) > a or o["measured"].get(LATENCY, math.inf) < la)
            for o in holders
        )
        if not dominated:
            front.append(s["id"])
    return sorted(front)


def choose(students, kpi):
    """The student to keep: best under the KPI among those that hold the guards; else the fastest
    (guards unmet).
    """
    students = [scored(s, kpi) for s in students]
    holders = [s for s in students if s["guards_hold"]]
    if holders:
        best = holders[0]
        for s in holders[1:]:
            if M.better(s["metrics"], best["metrics"], kpi):
                best = s
        return best
    return (
        min(students, key=lambda s: s.get("measured", {}).get(LATENCY, math.inf)) if students else None
    )


def shortfall(chosen):
    """The coded answer of ``student_shortfall`` when the chosen student breaks a guard: stop with the
    best one (the contract's first action; ``propose_revision`` is Astra's or the user's to choose).
    ``None`` when it holds them.
    """
    if chosen.get("guards_hold"):
        return None
    action = get_args(StudentShortfallDecision.model_fields["action"].annotation)[0]
    return StudentShortfallDecision.check(
        {"schema_version": 1, "action": action, "rationale": "no student holds every guard"}
    )
