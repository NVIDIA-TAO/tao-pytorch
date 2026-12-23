# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""The model gear's two search decisions: propose students (``student.search``) and keep the Pareto
pick (``student.pareto``).

Both are pure rules that never ask: they give the coded answers of the decision points
``search_space`` / ``students`` (``student.search``) and ``pareto_pick`` / ``student_shortfall``
(``student.pareto``). Every component that touches a model or the device
(``student.check-deployment``, ``.distill``, ``.evaluate``, ``.quantize``, ``.compile``) runs as its
own Job on a pack.
"""

from collections.abc import Mapping
from itertools import pairwise
from typing import Any

from khai.core.cv.api import SCHEMA_VERSION
from khai.core.cv.api import SearchSpace
from khai.core.cv.api import json_schema

from khai_pytorch.contracts import PARETO_SELECTOR, STUDENT_SEARCHER, schemas
from khai_pytorch.gear.decisions.nas.pareto import (
    choose,
    pareto_front,
    scored,
    shortfall,
)
from khai_pytorch.gear.decisions.nas.strategies import propose

SEARCH_COMPONENT = "student.search"
PARETO_COMPONENT = "student.pareto"
STUDENT = {
    "type": "object",
    "description": "One scored student: its id, task metrics {task: {metric: value}}, measurements "
    "on the target (latency_ms, memory_mb) and its checkpoint reference.",
    "required": ["id"],
    "properties": {
        "id": {"type": "string", "minLength": 1},
        "metrics": {"type": "object"},
        "measured": {"type": "object"},
        "checkpoint": {"type": "object"},
    },
}
ROUNDS = {
    "type": "array",
    "description": "The scores of earlier search rounds, one list of students per round.",
    "items": {"type": "array", "items": STUDENT},
}
SEARCH_INPUT = {
    "type": "object",
    "required": ["strategy", "space", "model", "candidates", "id_chars"],
    "additionalProperties": False,
    "properties": {
        "schema_version": {"const": SCHEMA_VERSION},
        "strategy": {"type": "string", "description": "The NAS controller strategy (gear/names.Strategy)."},
        "space": json_schema(SearchSpace),
        "model": {"type": "string", "minLength": 1, "description": "The teacher's model id."},
        "base": {"type": "object", "description": "The teacher's checkpoint reference (not read)."},
        "candidates": {"type": "integer", "minimum": 1, "description": "How many students to propose."},
        "id_chars": {"type": "integer", "minimum": 1, "description": "The longest student id."},
        "history": ROUNDS,
        "family": {
            "type": "array",
            "items": {"type": "string", "minLength": 1},
            "description": "The teacher's family from the model catalog, in the order to try: its "
            "variants (smallest first), then the other models of its family. The catalog candidates "
            "when space.candidates names none; the rule reads no catalog itself.",
        },
    },
}
PARETO_INPUT = {
    "type": "object",
    "required": ["scores", "kpi", "patience"],
    "additionalProperties": False,
    "properties": {
        "schema_version": {"const": SCHEMA_VERSION},
        "scores": {"type": "array", "items": STUDENT, "description": "This round's scored students."},
        "history": ROUNDS,
        "kpi": {"type": "object", "description": "The student KPI: objectives and guards."},
        "patience": {
            "type": "integer",
            "minimum": 1,
            "description": "Rounds the front may stay unchanged before improved turns false.",
        },
    },
}


def search_output_schema() -> dict[str, Any]:
    """The ``student-searcher`` kind's result (``StudentProposal``)."""
    return schemas(STUDENT_SEARCHER)[1]


def pareto_output_schema() -> dict[str, Any]:
    """The ``pareto-selector`` kind's result (``ParetoChoice``), with ``chosen`` and ``student``
    null when no student was scored or the pick has no checkpoint — what the rule returns then.
    """
    schema = schemas(PARETO_SELECTOR)[1]
    schema["properties"]["chosen"] = {"type": ["string", "null"]}
    schema["properties"]["student"] = {"type": ["object", "null"]}
    return schema


def search_students(request: Mapping[str, Any]) -> dict[str, Any]:
    """NAS controller step: propose the next students (``rule``: untried catalog candidates)."""
    tried = [s["id"] for round_scores in request.get("history", []) for s in round_scores]
    students = propose(request, tried)
    return {"schema_version": SCHEMA_VERSION, "students": students}


def select_pareto(request: Mapping[str, Any]) -> dict[str, Any]:
    """Keep the Pareto front over every round so far and the best student; ``improved`` is False once
    the front has not changed for ``patience`` rounds (the stage then stops and its final steps run).
    When the pick breaks a guard, ``shortfall`` carries the coded ``student_shortfall`` answer.
    """
    rounds, kpi = [*request.get("history", []), request["scores"]], request["kpi"]
    fronts = [pareto_front([s for r in rounds[: i + 1] for s in r], kpi) for i in range(len(rounds))]
    unchanged = 0
    for before, after in pairwise(fronts):
        unchanged = unchanged + 1 if after == before else 0
    best = choose([s for r in rounds for s in r], kpi)
    holds = bool(best and scored(best, kpi)["guards_hold"])
    answer = shortfall({"guards_hold": holds})
    return {
        "schema_version": SCHEMA_VERSION,
        "front": fronts[-1],
        "chosen": best["id"] if best else None,
        "student": (best or {}).get("checkpoint"),
        "guards_hold": holds,
        "improved": unchanged < request["patience"],
        **({"shortfall": dict(answer)} if answer else {}),
    }


def decide_search(call: Any) -> dict[str, Any]:
    """``student.search``: the students to try next (the call's answer and ``ask`` play no part:
    the guided strategies are not built)."""
    proposal = search_students(call.input)
    reason = f"{len(proposal['students'])} untried candidates by the {call.input['strategy']} strategy"
    return {"decision": proposal, "reason": reason}


def _pick_reason(choice: Mapping[str, Any]) -> str:
    """Why this pick: the best student that holds the guards, the fastest when none does, or none."""
    if choice["chosen"] is None:
        return "no student was scored"
    if choice["guards_hold"]:
        return f"{choice['chosen']} is the best student that holds every guard"
    return f"no student holds every guard: {choice['chosen']} is the fastest"


def decide_pareto(call: Any) -> dict[str, Any]:
    """``student.pareto``: the Pareto front, the pick and whether the search still improves (the
    call's answer and ``ask`` play no part)."""
    choice = select_pareto(call.input)
    return {"decision": choice, "reason": _pick_reason(choice)}
