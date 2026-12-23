# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""The result of a ``compress`` stage (component ``model.result``), a pure rule: the model the
stage delivers, read from the fit ladder's step results by their step ids.

A workflow names the component under ``result:`` (``workflows/compress.yaml``). It answers no
decision point and never asks: the engine calls it once, when the workflow's run has ended, and
each part the decision gives replaces the engine's default part of the stage result.

Input: ``{"schema_version", "gear", "workflow", "settings", "run", "results", "steps",
"decisions", "gpu_by_step", "execution_by_step", "documents"}``, the engine's whole result input.
The rule reads ``run.status`` and ``run.stop_cause`` (the engine's default result parts),
``results`` (step id -> that step's result document) and the ``id`` of each entry of ``steps``
(the run's steps, in run order). ``decisions`` (the session's answered decisions), ``gpu_by_step``
(the run's GPU-seconds by step), ``execution_by_step`` (the time each step's Jobs count against
the plan's execution budget) and ``documents`` (the JSON artifacts the results reference, by
sha256) are accepted and not read: with or without them the decision is the same.

Decision: ``{"schema_version", "result": {...}}`` with the parts ``metrics``, ``checkpoint``,
``report``, ``details`` and, for a student, ``model_id``; or ``{"schema_version", "no_result":
<reason>}`` when the run delivers no model.

The delivered model:

* the bound model, when its fit ladder met every limit (the gate ``compress_teacher`` holds, so
  the run stopped there): no ``model_id``, and the report names it ``teacher``;
* else the student the final steps fitted (``fit_student``): ``model_id`` is the ``chosen`` of the
  last Pareto pick that chose one (the steps whose id ends in ``pareto``, in run order),
  ``student`` when none did;
* none (``no_result``): a run that did not succeed (its stop cause, else ``failed``), one that
  fitted no student (its stop cause, else ``no student``) and a fit whose kept model no rung made.

``metrics`` are the kept rung's task metrics with its measurements, ``checkpoint`` is the URI that
rung's model reference carries, ``report`` names the rung and the ladder. ``details`` are empty:
the result's ``model_id`` names the student. The rule reads no file, catalog or artifact store.

A fit result is read as ``FITTED`` describes it: ``{"holds", "action", "model", "rungs": [{"action",
"model", "metrics", "measured"}]}``. One that is anything else is refused, naming its step.
"""

from collections.abc import Mapping
from dataclasses import dataclass
from typing import Any

from khai.core.cv.api import SCHEMA_VERSION
from khai.core.cv.api import decided
from khai.core.cv.api import check_json
from khai.core.cv.api import RunResultStatus

COMPONENT = "model.result"
GATE = "compress_teacher"  # the step id of the bound model's fit ladder (the workflow's gate)
FINAL_FIT = "fit_student"  # the step id of the chosen student's fit ladder
PARETO = "pareto"  # the step id of a round's Pareto pick ends with it (``<round>_pareto``)
TEACHER = "teacher"  # how the report names the bound model when one of its rungs meets every limit
STUDENT = "student"  # the delivered student's id when no Pareto pick names it
_TEXT = {"type": "string", "minLength": 1}
_REFERENCE = {
    "type": "object",
    "description": "An artifact reference; the rule reads its uri.",
    "required": ["uri"],
    "properties": {"uri": _TEXT},
}
_RUNG = {
    "type": "object",
    "description": "One rung the ladder tried: its action, the model it made, that model's task "
    "metrics and its measurements on the target.",
    "required": ["action", "model", "metrics", "measured"],
    "properties": {
        "action": _TEXT,
        "model": _REFERENCE,
        "metrics": {"type": "object", "additionalProperties": {"type": "number"}},
        "measured": {"type": "object", "additionalProperties": {"type": "number"}},
    },
}
FITTED = {
    "type": "object",
    "description": "A fit step's result as the rule reads it: the action kept, the kept model and "
    "every rung tried, in order.",
    "required": ["action"],
    "properties": {
        "action": _TEXT,
        "holds": {"type": "boolean"},
        "model": {"anyOf": [_REFERENCE, {"type": "null"}]},
        "rungs": {"type": "array", "items": _RUNG},
    },
}
_RUN = {
    "type": "object",
    "description": "The engine's default result parts of the run; the rule reads how it ended.",
    "required": ["status", "stop_cause"],
    "properties": {
        "status": {"type": "string", "description": "How the run ended (vocab.RunResultStatus)."},
        "stop_cause": {"type": ["string", "null"], "description": "The engine's stop cause, if any."},
    },
}
_STEP = {
    "type": "object",
    "description": "One step of the run; the rule reads its id.",
    "required": ["id"],
    "properties": {"id": _TEXT, "result": {"description": "The stored result's reference (not read)."}},
}
INPUT = {
    "type": "object",
    "required": ["schema_version", "run", "results", "steps"],
    "additionalProperties": False,
    "properties": {
        "schema_version": {"const": SCHEMA_VERSION},
        "gear": {"type": "string", "description": "The stage's gear (not read)."},
        "workflow": {"type": "string", "description": "The workflow's id (not read)."},
        "settings": {"type": "object", "description": "The run's workflow settings (not read)."},
        "kpi": {"type": "object", "description": "The task's KPI (not read)."},
        "run": _RUN,
        "results": {"type": "object", "description": "Step id -> that step's result document."},
        "steps": {"type": "array", "items": _STEP, "description": "The run's steps, in run order."},
        "decisions": {
            "type": "array",
            "items": {"type": "object"},
            "description": "The session's answered decisions, each {step, point, answered_by} (not read).",
        },
        "gpu_by_step": {
            "anyOf": [{"type": "object", "additionalProperties": {"type": "number"}}, {"type": "null"}],
            "description": "The run's GPU-seconds by step id (not read).",
        },
        "execution_by_step": {
            "anyOf": [{"type": "object"}, {"type": "null"}],
            "description": "The time each step's Jobs count against the plan's execution budget "
            "(not read).",
        },
        "documents": {
            "type": "object",
            "description": "The JSON artifacts the step results reference, by sha256 (not read).",
        },
    },
}
_PARTS = {
    "type": "object",
    "description": "The parts of the stage result the gear gives; each replaces the engine's.",
    "additionalProperties": False,
    "properties": {
        "metrics": {"type": "object", "additionalProperties": {"type": "number"}},
        "checkpoint": _TEXT,
        "model_id": _TEXT,
        "report": _TEXT,
        "details": {"type": "object", "description": "The gear's part: gear.yaml result."},
    },
}
_VERSION = {"const": SCHEMA_VERSION}
OUTPUT = {
    "oneOf": [
        {
            "type": "object",
            "required": ["schema_version", "result"],
            "additionalProperties": False,
            "properties": {"schema_version": _VERSION, "result": _PARTS},
        },
        {
            "type": "object",
            "required": ["schema_version", "no_result"],
            "additionalProperties": False,
            "properties": {"schema_version": _VERSION, "no_result": _TEXT},
        },
    ]
}


@dataclass(frozen=True)
class Delivered:
    """The model a stage delivers: how the report names it, the id of the fit step that fitted it
    and the result parts that name it (a student's ``model_id``; none for the bound model).
    """

    name: str
    fit: str
    named: Mapping[str, str]


def _no_result(reason: str) -> dict[str, Any]:
    """The decision of a run that delivers no model, with why."""
    return {"schema_version": SCHEMA_VERSION, "no_result": reason}


def _chosen(request: Mapping[str, Any]) -> str:
    """The id of the student the last Pareto pick chose; ``student`` when no pick chose one."""
    results = request["results"]
    picks = [step["id"] for step in request["steps"] if step["id"].endswith(PARETO)]
    chosen = [results[pick].get("chosen") for pick in picks if isinstance(results.get(pick), Mapping)]
    return next((pick for pick in reversed(chosen) if pick), STUDENT)


def _delivered(request: Mapping[str, Any]) -> Delivered | None:
    """The model the run delivers: the bound one when the gate holds, else the fitted student;
    ``None`` when the run fitted none.
    """
    results = request["results"]
    if (results.get(GATE) or {}).get("holds"):
        return Delivered(TEACHER, GATE, {})
    if FINAL_FIT in results:
        chosen = _chosen(request)
        return Delivered(chosen, FINAL_FIT, {"model_id": chosen})
    return None


def _kept_rung(fitted: Mapping[str, Any]) -> Mapping[str, Any] | None:
    """The rung that made the fit's kept model; ``None`` when no rung did."""
    kept = fitted.get("model")
    return next((rung for rung in fitted.get("rungs", []) if rung["model"] == kept), None)


def _parts(delivered: Delivered, fitted: Mapping[str, Any]) -> dict[str, Any] | None:
    """The result parts of ``delivered`` from its fit result; ``None`` when no rung made the
    model the fit kept.
    """
    rung = _kept_rung(fitted)
    if rung is None:
        return None
    ladder = " -> ".join(entry["action"] for entry in fitted["rungs"])
    return {
        "metrics": {**rung["metrics"], **rung["measured"]},
        **delivered.named,
        "checkpoint": rung["model"]["uri"],
        "report": f"{rung['action']} rung of {delivered.name}; fit ladder {ladder} ({fitted['action']})",
        "details": {},
    }


def stage_result(request: Mapping[str, Any]) -> dict[str, Any]:
    """The decision for one ended ``compress`` run: the delivered model's result parts, or
    ``no_result`` with the reason. ``ValidationError`` naming the step for a fit result that is
    not ``FITTED``.
    """
    run = request["run"]
    if run["status"] != RunResultStatus.SUCCEEDED.value:
        return _no_result(run["stop_cause"] or "failed")
    delivered = _delivered(request)
    if delivered is None:
        return _no_result(run["stop_cause"] or "no student")
    fitted = request["results"][delivered.fit]
    check_json(fitted, FITTED, f"fit result of step {delivered.fit}")
    parts = _parts(delivered, fitted)
    if parts is None:
        return _no_result("the fit ladder measured nothing")
    return {"schema_version": SCHEMA_VERSION, "result": parts}


def decide_result(call: Any) -> dict[str, Any]:
    """``model.result`` as a decision (the call's answer and ``ask`` play no part: the rule never
    asks).
    """
    decision = stage_result(call.input)
    return decided(decision, decision.get("no_result") or decision["result"]["report"])


__all__ = [
    "COMPONENT",
    "FINAL_FIT",
    "FITTED",
    "GATE",
    "INPUT",
    "OUTPUT",
    "PARETO",
    "STUDENT",
    "TEACHER",
    "decide_result",
    "stage_result",
]
