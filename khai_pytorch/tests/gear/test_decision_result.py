# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""The stage result of ``compress`` (``gear/decisions/result.py``, component ``model.result``) as
a pure rule, through the ``decide`` flow (so the input and the decision are checked against the
registered schemas).

The cases are tao-khai's own of the function this rule replaced
(``khai/harness/cv/runner/gears/model_gear/result.py`` ``compress_result``, which left tao-khai):
the same step results, and for each the result that function gave. What it returned for each
case is recorded in ``fixtures/tao_core_rules.json`` (``fixtures/make_tao_core_rules.py``, from
the last tao-khai commit that carried it), and each case is compared with the record
(``test_each_case_equals_what_tao_khais_function_returned``)."""

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import pytest
import yaml
from khai.core.errors import KhaiError
from khai.core.validation import validate_json
from khai.op.api import register_gear_decisions
from khai.op.decisions import decide
from khai.op.plugins import Registries
from khai_pytorch.gear.decisions import DECISIONS
from khai_pytorch.gear.decisions import result as rule

GEAR = Path(__file__).resolve().parents[2] / "gear"
RECORD = Path(__file__).resolve().parent / "fixtures" / "tao_core_rules.json"
PARTS = ("metrics", "checkpoint", "model_id", "report", "details")  # what a result decision may give
MEASURED = {"latency_ms": 12.5, "memory_mb": 512.0}
SLOW = {"latency_ms": 31.0, "memory_mb": 900.0}
FP16_METRICS, INT8_METRICS = {"map": 0.79}, {"map": 0.76}
FP16 = {"uri": "file:///cache/fp16", "sha256": "f" * 64, "schema": "quantized-checkpoint"}
INT8 = {"uri": "file:///cache/int8", "sha256": "8" * 64, "schema": "quantized-checkpoint"}
GATE_STEP = ("compress_teacher", "fit")
FIT_STEP = ("fit_student", "fit")
PICKS = [("i1_pareto", "keep_pareto"), ("i2_pareto", "keep_pareto")]
# The engine's run states that are a succeeded run result (``runner.results.RUN_STATUS``).
SUCCEEDED_STATES = ("succeeded", "stopped")
# The engine's default result parts of a run: what a workflow without ``result`` would report.
DEFAULT = {"metrics": {"map": 0.5}, "checkpoint": "file:///start.pth", "report": "target_met: kpi_target_reached",
           "artifacts": {}}
KEPT = {"metrics": {**INT8_METRICS, **MEASURED}, "checkpoint": INT8["uri"], "details": {}}
LADDER = "fit ladder fp16 -> int8 (int8)"


def fitted(holds=True, **changes):
    """A fit step's result as the rule reads it: the FP16 rung missed a limit, the INT8 rung made
    the kept model; ``holds``: whether it meets every limit."""
    rungs = [{"action": "fp16", "model": FP16, "metrics": FP16_METRICS, "measured": SLOW, "holds": False},
             {"action": "int8", "model": INT8, "metrics": INT8_METRICS, "measured": MEASURED, "holds": holds}]
    return {"schema_version": 1, "action": "int8", "holds": holds, "model": INT8, "rungs": rungs, **changes}


@dataclass(frozen=True)
class Case:
    """One ended run: the engine's run state and reason, its steps in run order, their results,
    and what tao-khai's function gave for it: the result parts, or the reason there is none."""

    state: str
    reason: str | None
    steps: list
    results: dict
    parts: dict[str, Any] | None = None
    no_result: str | None = None

    def engine_run(self) -> dict:
        """The engine's run record, as tao-khai's function read it."""
        graph = [{"id": step_id, "component": step} for step_id, step in self.steps]
        return {"id": "run_1", "status": self.state, "reason": self.reason, "graph": {"steps": graph}}

    def input(self) -> dict:
        """The decide input the engine builds of this run (``run``: its default result parts)."""
        status = "succeeded" if self.state in SUCCEEDED_STATES else "failed"
        run = {"status": status, "stop_reason": "", "stop_cause": self.reason or "", **DEFAULT}
        steps = [
            {"id": step_id, "step": step, "state": "completed", "result": None}
            for step_id, step in self.steps
        ]
        return {"schema_version": 1, "gear": "model_gear", "workflow": "compress", "settings": {},
                "kpi": {"objectives": [{"metric": "map"}]},
                "run": run, "results": self.results, "steps": steps}


def searched(picks, **case):
    """A run whose bound model missed a limit and whose final steps fitted a student; ``picks``:
    the ``chosen`` of each round's Pareto pick, in order (None: the pick has no result)."""
    chosen = {step[0]: {"front": [], "improved": True, "chosen": pick} for step, pick in zip(PICKS, picks)}
    results = {"compress_teacher": fitted(holds=False),
               **{step: given for step, given in chosen.items() if given["chosen"] is not None},
               "fit_student": fitted()}
    steps = [GATE_STEP, *PICKS[: len(picks)], FIT_STEP]
    return Case("succeeded", "graph_completed", steps, results, **case)


def student(model_id):
    return {**KEPT, "model_id": model_id, "report": f"int8 rung of {model_id}; {LADDER}"}


TEACHER = {**KEPT, "report": f"int8 rung of teacher; {LADDER}"}
UNCHOSEN = {"compress_teacher": fitted(holds=False), "fit_student": fitted(),
            "i1_pareto": {"front": [], "improved": True, "chosen": "student-a"},
            "i2_pareto": {"front": [], "improved": False, "chosen": None}}
CASES = {
    "the gate holds: the bound model": Case(
        "stopped", "deployment_met", [GATE_STEP], {"compress_teacher": fitted()}, parts=TEACHER),
    "the gate wins over a fitted student": Case(
        "succeeded", None, [GATE_STEP, FIT_STEP],
        {"compress_teacher": fitted(), "fit_student": fitted(action="fp16", model=FP16)}, parts=TEACHER),
    "the last pick names the student": searched(["student-a", "student-b"], parts=student("student-b")),
    "an earlier round's pick": searched(["student-a", None], parts=student("student-a")),
    "no pick chose": searched([None, None], parts=student("student")),
    "no round": searched([], parts=student("student")),
    "a pick that chose nothing is skipped": Case(
        "succeeded", "graph_completed", [GATE_STEP, *PICKS, FIT_STEP], UNCHOSEN, parts=student("student-a")),
    "no student, the run's reason": Case(
        "stopped", "pareto_converged", [GATE_STEP, PICKS[0]], {"compress_teacher": fitted(holds=False)},
        no_result="pareto_converged"),
    "no student, no reason": Case(
        "stopped", None, [GATE_STEP, PICKS[0]], {"compress_teacher": fitted(holds=False)},
        no_result="no student"),
    "a failed run, its reason": Case(
        "failed", "step short failed", [GATE_STEP], {"compress_teacher": fitted()},
        no_result="step short failed"),
    "a failed run, no reason": Case(
        "failed", None, [GATE_STEP], {"compress_teacher": fitted()}, no_result="failed"),
    "a run that needs recovery": Case(
        "needs_recovery", "", [GATE_STEP], {"compress_teacher": fitted()}, no_result="failed"),
    "the kept model is no rung's": Case(
        "stopped", "deployment_met", [GATE_STEP], {"compress_teacher": fitted(model=None)},
        no_result="the fit ladder measured nothing"),
}


def _tables():
    tables = Registries()
    register_gear_decisions(tables, DECISIONS)
    return tables.decisions


def decided(document, ask=False):
    """What ``model.result`` decides for the decide input ``document``."""
    return decide({"component": "model.result", "input": document, "ask": ask}, _tables())["decision"]


def reported(parts):
    """The stage result's parts a result decision may give, of ``parts``."""
    return {name: parts[name] for name in PARTS if name in parts}


def test_the_cases_are_tao_khais():
    assert len(CASES) == 13 and sum(case.parts is not None for case in CASES.values()) == 7


@pytest.mark.parametrize("name", CASES)
def test_each_case_gives_what_tao_khais_function_gave(name):
    """The decision's ``result`` merged over the engine's default parts is the result tao-khai's
    function gave (it reported no ``details``: the session's default, empty); a run without a
    result says the function's reason."""
    case = CASES[name]
    document = case.input()
    decision = decided(document)
    if case.no_result is not None:
        assert decision == {"schema_version": 1, "no_result": case.no_result}
        return
    assert set(decision) == {"schema_version", "result"}
    assert reported({**document["run"], **decision["result"]}) == case.parts
    assert ("model_id" in decision["result"]) == ("model_id" in case.parts)


@pytest.mark.parametrize("name", CASES)
def test_the_engines_whole_input_is_accepted_and_decides_the_same(name):
    """The engine's result input also carries the session's answered ``decisions``, the run's
    ``gpu_by_step`` and the JSON ``documents`` the step results reference; the rule reads none."""
    document = CASES[name].input()
    answered = [{"step": "compress_teacher", "point": "next_fit_action", "answered_by": "policy"}]
    documents = {"a" * 64: {"schema_version": 1, "rows": [1, 2]}, "b" * 64: [{"query": "q"}]}
    whole = {
        **document,
        "decisions": answered,
        "gpu_by_step": {"i1_fit": 12.5},
        "execution_by_step": {"i1_fit": 2.5},
        "documents": documents,
    }
    assert set(whole) == set(rule.INPUT["properties"])
    assert decided(whole) == decided(document)
    assert decided(
        {**document, "decisions": [], "gpu_by_step": None, "execution_by_step": None, "documents": {}}
    ) == decided(document)
    with pytest.raises(KhaiError, match="Invalid input of decision model.result"):
        decided({**whole, "unknown": 1})


def _returned() -> dict:
    """What tao-khai's ``compress_result`` returned for each case, recorded before it left
    tao-khai (read when a test runs: the recorder imports this module's cases)."""
    return json.loads(RECORD.read_text())["compress_result"]


def test_the_record_holds_every_case():
    assert set(_returned()) == set(CASES)


@pytest.mark.parametrize("name", CASES)
def test_each_case_equals_what_tao_khais_function_returned(name):
    """Each case against what tao-khai's own function returned for the same step results: the
    decision's ``result`` merged over the default parts equals its output over the session's
    default ``details``; its ``NoResult`` reason is the decision's ``no_result``."""
    document = CASES[name].input()
    decision = decided(document)
    was = _returned()[name]
    if "no_result" in was:
        assert decision == {"schema_version": 1, "no_result": was["no_result"]}
        return
    assert reported({**document["run"], **decision["result"]}) == {"details": {}, **was["result"]}


def test_the_details_fit_the_gears_result_schema():
    schema = yaml.safe_load((GEAR / "gear.yaml").read_text())["result"]
    given = [decided(case.input())["result"]["details"] for case in CASES.values() if case.parts is not None]
    assert len(given) == 7
    for details in given:
        validate_json(details, schema)


def test_a_fit_result_the_rule_cannot_read_is_refused_naming_its_step():
    """A rung that names its model ``checkpoint`` (as a fit contract tao-khai once had did) is
    one the rule (like tao-khai's function, which raised ``KeyError``) does not read: a coded
    refusal."""
    read = fitted()
    rungs = [{key.replace("model", "checkpoint"): value for key, value in rung.items()} for rung in read["rungs"]]
    broken = ({**read, "rungs": rungs}, {**read, "action": None}, [],
              {**read, "rungs": [{**read["rungs"][1], "measured": None}]})
    for result in broken:
        document = Case("stopped", "deployment_met", [GATE_STEP], {"compress_teacher": result}).input()
        if isinstance(result, dict):
            with pytest.raises(KhaiError, match="fit result of step compress_teacher"):
                decided(document)
        else:  # a result that is no document holds nothing: the run fitted no student
            assert decided(document) == {"schema_version": 1, "no_result": "deployment_met"}


def test_the_rule_never_asks_and_requires_only_what_it_reads():
    case = CASES["the last pick names the student"]
    document = case.input()
    assert decided(document, ask=True) == decided(document)
    read = {key: document[key] for key in ("schema_version", "run", "results", "steps")}
    read["run"] = {key: document["run"][key] for key in ("status", "stop_cause")}
    read["steps"] = [{"id": step["id"]} for step in document["steps"]]
    assert decided(read) == decided(document)
    for missing in ("run", "results", "steps"):
        with pytest.raises(KhaiError, match="input of decision model.result"):
            decided({key: value for key, value in document.items() if key != missing})
    with pytest.raises(KhaiError):
        decided({**document, "unknown": 1})


def test_a_decision_is_a_result_or_a_reason_never_both():
    parts = {"schema_version": 1, "result": {"metrics": {"map": 0.5}}}
    reason = {"schema_version": 1, "no_result": "no student"}
    validate_json(parts, rule.OUTPUT)
    validate_json(reason, rule.OUTPUT)
    for refused in ({**parts, **reason}, {"schema_version": 1}, {"schema_version": 1, "no_result": ""},
                    {"schema_version": 1, "result": {"artifacts": {}}}, {"schema_version": 1, "pending": {}}):
        with pytest.raises(ValueError):
            validate_json(refused, rule.OUTPUT)


def test_the_step_ids_the_rule_reads_are_the_workflows():
    """The rule finds the fit ladders and the Pareto picks by the ids ``compress.yaml`` gives them."""
    workflow = yaml.safe_load((GEAR / "workflows" / "compress.yaml").read_text())
    assert workflow["result"] == rule.COMPONENT

    def ids(section, step):
        return [entry.get("id", entry["step"]) for entry in workflow[section] if entry["step"] == step]

    assert ids("gate", "fit") == [rule.GATE]
    assert ids("final", "fit") == [rule.FINAL_FIT]
    assert ids("round", "keep_pareto") == [rule.PARETO]
