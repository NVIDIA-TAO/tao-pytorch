# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""The ``quantize`` layout (``model.quantize.layout``) against the builder it replaces, on
tao-khai's engine.

tao-khai's only ``quantize`` builder is its generic one (``runner.steps.build``) over the
``build`` list ``steps.yaml`` declared (``LISTED``, kept here as it was). For every precision and
option combination, in every surrounding plan, both lay out the same step on their own copy of
the same plan:

* the list, through ``steps.builder`` with the list installed;
* the layout, through ``steps.builder`` with ``steps.yaml`` as it is: tao-khai's layout builder
  (``runner.steps.layout``) sends the decide request, checks the decision and lays out its list.

Everything they record is compared. For INT8 and FP8 it is identical; for FP16 the only
difference is the two calibration fields the list always wrote, which ``QuantizeRequest``
refuses: every request the layout writes is a valid ``QuantizeRequest``, the list's FP16 one is
not."""

import itertools
import json
from copy import deepcopy
from pathlib import Path
from types import SimpleNamespace

import pytest
import yaml
from khai.core.cv.vocab import COMPONENT_VERSION, Answerer, QuantizedPrecision, Role
from khai.core.cv.workflows.declarations import Declarations, declarations, installed
from khai.core.cv.workflows.steps import options
from khai.harness.cv.runner import steps as engine_steps
from khai.harness.cv.runner.steps import StepPlan
from khai.harness.cv.runner.steps import layout as engine_layout
from khai.op.api import register_gear_decisions
from khai.op.decisions import decide
from khai.op.plugins import Registries
from khai_pytorch.contracts import QuantizeRequest
from khai_pytorch.gear.decisions import DECISIONS

GEAR = Path(__file__).resolve().parents[2] / "gear"
# The build list ``steps.yaml`` declared for ``quantize`` before its layout.
LISTED = [{
    "component": "student.quantize",
    "request": {
        "schema_version": 1,
        "model": {"$binding": "model"},
        "pack": {"$binding": "pack"},
        "config": {"$binding": "config"},
        "checkpoint": {"$slot": "student"},
        "precision": {"$option": "precision"},
        "calibration": {"$dataset": {"$option": "calibrate_on"}},
        "calibration_role": {"$option": "calibrate_on"},
    },
    "give": {"student": ["checkpoint"]},
}]
CALIBRATION = ("calibration", "calibration_role")  # what the list wrote for every precision
CALIBRATED = ("int8", "fp8")
PRECISIONS = tuple(QuantizedPrecision.values())
ROLES = (None, "calibration", "proxy", "benchmark")  # ``calibrate_on``; None: the option's default
PARTS = (None, "gate", "baseline", "round", "final")
STEP_IDS = ("quantize", "i2_quantize")
STUDENTS = (
    {"$from": "pareto", "path": ["student"]},
    {"$from": "i2_full", "path": ["student"], "else": {"$from": "i2_pareto", "path": ["student"]}},
    {"$from": "fit_student", "path": ["model"]},
)
QUANTIZED = {"uri": "file:///cache/quantized", "sha256": "c" * 64, "schema": "quantized-checkpoint"}
KPI = {"objectives": [{"task": "retrieval", "metric": "map", "direction": "maximize", "target": 0.9}],
       "guards": [{"metric": "latency_ms", "max": 20}]}
# Plan state the step does not read: none of it, and a run in its second round.
AMBIENT = {
    "bare": {},
    "rich": {"kpi": KPI, "scoring": {"threshold": 0.5}, "round": 2, "rounds": 3,
             "trained": [{"$from": "i1_select", "path": ["sample_ids"]}],
             "kept": [{"$from": "i1_best", "path": ["accepted"]}],
             "search_history": [{"$from": "i1_score", "path": ["scores"]}],
             "slots": {"students": {"$from": "i2_propose", "path": ["students"]},
                       "exported": {"$from": "export", "path": []}}},
}


@pytest.fixture(autouse=True)
def no_model_catalog(monkeypatch):
    """The toy bindings are in no model catalog: tao-khai's layout builder, which reads the
    catalog for the bound model's family, is given an empty one (so the session's and the
    plug-in's declarations of this repository's models cannot clash in it)."""
    monkeypatch.setattr(engine_layout, "model_manifests", dict)


def _spec(**facts):
    """A bound model's facts, as tao-khai's layout builder reads them."""
    known = {"analyzer": "analyze.toy.referring", "failure_kinds": ("miss",), "configuration": None,
             "task_profile": "referring", "data_format": "coco", "operations": ("train", "evaluate"),
             "metric": "map", "metrics": ("map",), "supports_epochs": False, "manifest": {}}
    return SimpleNamespace(**{**known, **facts})


def _binding(**fields):
    """A bound model as tao-khai's runner reads it (``profile``, ``ModelBinding``'s property)."""
    return SimpleNamespace(profile=fields["spec"].task_profile, **fields)


BINDINGS = {
    "a pack folder": _binding(model="toy-model", pack="packs/toy", config={"lr": 0.01}, options={},
                              spec=_spec()),
    "a built-in pack": _binding(model="toy-s", pack="", config={}, options={"device": "cpu"},
                                spec=_spec(supports_epochs=True, manifest={"variants": ["toy-xs"]})),
}


def _dataset(role):
    return {"uri": f"file:///data/{role}", "sha256": f"{len(role):064x}", "schema": "khai.dataset.v1"}


def _document(steps):
    """The declarations of a gear with the step types ``steps``; ``gear.yaml`` without the
    workflow it names (none is read here)."""
    gear = yaml.safe_load((GEAR / "gear.yaml").read_text())
    gear.pop("workflow")
    entry = {"gear": gear, "steps": {name: step for name, step in steps.items() if name != "slots"},
             "slots": steps.get("slots", {})}
    return Declarations.model_validate({"gears": {gear["name"]: entry}})


def _laid_out():
    """The gear's step types as ``steps.yaml`` declares them: ``quantize`` names its layout."""
    return _document(yaml.safe_load((GEAR / "steps.yaml").read_text()))


def _listed():
    """The gear's step types with ``quantize`` laid out by ``LISTED`` instead of its layout."""
    steps = yaml.safe_load((GEAR / "steps.yaml").read_text())
    steps["quantize"] = {key: value for key, value in steps["quantize"].items() if key != "layout"}
    steps["quantize"]["build"] = deepcopy(LISTED)
    return _document(steps)


class _Decisions:
    """The engine's decide Jobs, answered in process by the decisions the plug-in registers."""

    def __init__(self):
        tables = Registries()
        register_gear_decisions(tables, DECISIONS)
        self.table, self.asked = tables.decisions, []

    def decide(self, request, step_id, inputs=()):
        # a plan without a run context stages no inputs: the request carries its fields inline
        assert not inputs and "context" not in request, (inputs, request.get("context"))
        self.asked.append((step_id, request["component"]))
        return decide(request, self.table)


def _plan(case, decisions):
    """A fresh plan in the surroundings of ``case``, every dataset role staged."""
    ambient = AMBIENT[case["ambient"]]
    plan = StepPlan(
        SimpleNamespace(operations=SimpleNamespace(decisions=lambda: decisions)),
        BINDINGS[case["binding"]],
        checkpoint={"uri": "file:///start.pth"},
        datasets={role: _dataset(role) for role in Role.values()},
        kpi=deepcopy(ambient.get("kpi")),
        scoring=deepcopy(ambient.get("scoring")),
        snapshots={},
        answerer=Answerer.POLICY,
        state_names=declarations().state_names(),
    )
    plan.part, plan.round, plan.rounds = case["part"], ambient.get("round", 0), ambient.get("rounds", 0)
    plan.slots.update(deepcopy({**ambient.get("slots", {}), "student": case["student"]}))
    plan.trained, plan.kept = deepcopy(ambient.get("trained", [])), deepcopy(ambient.get("kept", []))
    if "search_history" in ambient:
        plan.state["search_history"] = deepcopy(ambient["search_history"])
    return plan


def _laid(case):
    """Everything laying out the step of ``case`` records on a fresh plan (with the installed
    step types), as JSON data, and the decide Jobs it took."""
    decisions = _Decisions()
    entry = {"step": "quantize", "precision": case["precision"]}
    if case["role"] is not None:
        entry["calibrate_on"] = case["role"]
    plan = _plan(case, decisions)
    engine_steps.builder("quantize")(plan, case["id"], options(entry))
    recorded = {"steps": plan.steps, "slots": plan.slots, "sources": plan.sources, "state": plan.state,
                "trained": plan.trained, "kept": plan.kept, "round": plan.round, "rounds": plan.rounds,
                "part": plan.part}
    return json.loads(json.dumps(recorded)), decisions.asked


def _recorded(cases, declared):
    """``_laid`` for each of ``cases``, with the step types ``declared`` installed."""
    with installed(declared):
        return [_laid(case) for case in cases]


def every_surrounding():
    """Every plan a step may be laid out in: each binding, in each ambient state, in each part,
    under each step id (40)."""
    names = ("binding", "ambient", "part", "id")
    return [dict(zip(names, values)) for values in itertools.product(BINDINGS, AMBIENT, PARTS, STEP_IDS)]


def some_surroundings():
    """Ten of them: every part under every step id, the bindings and the ambient states taking
    turns, so each value of each axis occurs."""
    spread = zip(itertools.product(PARTS, STEP_IDS), itertools.cycle(itertools.product(BINDINGS, AMBIENT)))
    return [{"binding": binding, "ambient": ambient, "part": part, "id": step_id}
            for (part, step_id), (binding, ambient) in spread]


def cases(surroundings):
    """Every precision, ``calibrate_on`` and student reference (36) in each of ``surroundings``."""
    names = ("precision", "role", "student")
    choices = [dict(zip(names, values)) for values in itertools.product(PRECISIONS, ROLES, STUDENTS)]
    return [{**surrounding, **choice} for surrounding in surroundings for choice in choices]


def _sent(recorded):
    """The request the step's one Job is sent, its links resolved as the engine resolves them
    when the Job runs."""
    (step,) = recorded["steps"]
    return {**step["input"], "checkpoint": QUANTIZED}


def _without_calibration(recorded):
    """``recorded`` with the two calibration fields taken out of the step's request."""
    trimmed = deepcopy(recorded)
    for name in CALIBRATION:
        del trimmed["steps"][0]["input"][name]
    return trimmed


def compared(checked):
    """Lay out each case of ``checked`` both ways and compare: ``(identical, differing in the
    calibration fields alone)`` case counts; ``AssertionError`` on any other difference."""
    laid_out = _laid_out()
    assert laid_out.step_types()["quantize"][1]["layout"] == "model.quantize.layout"
    same = trimmed = 0
    sides = zip(checked, _recorded(checked, _listed()), _recorded(checked, laid_out), strict=True)
    for case, (was, no_job), (now, asked) in sides:
        assert (no_job, asked) == ([], [(case["id"], "model.quantize.layout")]), case
        (step,) = now["steps"]
        assert (step["id"], step["component"], step["version"]) == (case["id"], "student.quantize", COMPONENT_VERSION)
        QuantizeRequest.check(_sent(now))
        if case["precision"] in CALIBRATED:
            assert json.dumps(now) == json.dumps(was), case  # equal, the request's field order too
            QuantizeRequest.check(_sent(was))
            same += 1
        else:
            assert set(was["steps"][0]["input"]) - set(step["input"]) == set(CALIBRATION), case
            assert json.dumps(now) == json.dumps(_without_calibration(was)), case
            with pytest.raises(ValueError, match="fp16 quantization is not calibrated"):
                QuantizeRequest.check(_sent(was))
            trimmed += 1
    return same, trimmed


def test_the_layout_lays_out_what_the_list_did_but_for_the_calibration_fp16_has_none():
    """Every precision and option combination, in ten surroundings (over all forty,
    ``compared(cases(every_surrounding()))`` gives ``(960, 480)``)."""
    surroundings = some_surroundings()
    assert len(every_surrounding()) == 40 and len(surroundings) == 10
    for axis in ("binding", "ambient", "part", "id"):
        assert {one[axis] for one in surroundings} == {one[axis] for one in every_surrounding()}
    assert compared(cases(surroundings)) == (240, 120)


def test_the_calibration_is_the_role_the_step_names_or_its_default():
    surrounding = {"binding": "a pack folder", "ambient": "bare", "part": "final", "id": "quantize"}
    for precision, role in itertools.product(CALIBRATED, ROLES):
        case = {**surrounding, "precision": precision, "role": role, "student": STUDENTS[0]}
        ((recorded, _),) = _recorded([case], _laid_out())
        (step,) = recorded["steps"]
        named = role or "proxy"
        assert step["input"]["calibration"] == _dataset(named)
        assert step["input"]["calibration_role"] == named
        assert list(step["input"]) == [*LISTED[0]["request"]]
