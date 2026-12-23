# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""The gear's declarations (``gear/``: ``gear.yaml``, ``steps.yaml``, ``components.yaml``,
``workflows/``) validate with tao-khai's declaration checks for the keys tao-khai knows; tao-khai
declares no catalog of its own, so each declared step type and workflow is checked on its own
(``build`` lists against the build grammar, workflows with ``check_workflow``).

``REFUSED`` records the keys the gear writes that tao-khai's checker does not know yet; they are
taken out before its checks run. The record is exact: when tao-khai learns a key, the test that
compares it fails, and the key leaves the record."""

import json
from copy import deepcopy
from pathlib import Path
from types import SimpleNamespace

import pytest
import yaml
from khai.core.cv.schema.common import SearchSpace
from khai.core.cv.schema.workflow import Workflow
from khai.core.cv.validation import json_schema
from khai.core.cv.vocab import (
    COMPONENT_VERSION,
    Answerer,
    QuantizedPrecision,
    Role,
    StopCause,
)
from khai.core.cv.workflows.declarations import (
    Declarations,
    GearDeclaration,
    GearEntry,
    declarations,
    installed,
    load_components,
)
from khai.core.cv.workflows.engine import ENGINE_ENTRY
from khai.core.cv.workflows.steps import (
    TYPES,
    OptionSpec,
    StepType,
    options,
)
from khai.core.cv.workflows.steps import steps as step_catalog
from khai.core.cv.workflows.validate import check_workflow, resolve, settings_properties
from khai.core.validation import validate_json, validate_schema
from khai.harness.cv.runner import steps as engine_steps
from khai.harness.cv.runner.steps import StepPlan
from khai.op.plugins import active as active_plugins
from khai_pytorch.gear.decisions import DECISIONS
from khai_pytorch.gear.decisions.answers import ANSWERS
from khai_pytorch.gear.names import FIT_RUNGS, STOP_CAUSES, Strategy

PACKAGE = Path(__file__).resolve().parents[2]
GEAR = PACKAGE / "gear"
# The keys the gear writes that tao-khai's checker does not know yet (the test below fails when
# it learns one, so this record only ever shrinks).
REFUSED = {
    "gear.yaml": [],
    "steps.yaml, a step type": [],
    "steps.yaml, an option": [],
    "a workflow": [],
    "the gear's entry": [],
}
# The workflows that name a stage-result decision: workflow id -> its component.
RESULTS = {"compress": "model.result"}
# The step types a decision of ``gear/decisions/layout`` lays out: step type -> its component.
# ``student_eval`` is declared by the gear's deploy image and laid out here too.
LAYOUTS = {
    "train": "model.train.layout",
    "search_student": "model.search_student.layout",
    "keep_pareto": "model.keep_pareto.layout",
    "quantize": "model.quantize.layout",
}
# The option types of one gear that tao-khai's ``TYPES`` still names; no option here uses one.
GEAR_TYPES = {"data_source", "distill_mode", "strategy", "quantized_precision", "fit_actions",
              "search_space", "selection_policy", "hyperparameter_space", "hpo_method"}
# What tao-khai's ``defaults.py`` held for the model gear when its settings moved here.
WAS_DEFAULTS = {"budget_splits": {"search": 0.6, "distill": 0.25, "reserve": 0.15}, "student_id_chars": 48}


def _yaml(path: Path):
    return yaml.safe_load(path.read_text()) or {}


def _without(document, keys):
    return {key: value for key, value in document.items() if key not in keys}


def _workflows() -> dict:
    return {path.stem: _yaml(path) for path in sorted((GEAR / "workflows").glob("*.yaml"))}


def _entry() -> dict:
    """The gear's whole entry, as its files declare it."""
    steps = _yaml(GEAR / "steps.yaml")
    return {"gear": _yaml(GEAR / "gear.yaml"), "steps": _without(steps, ("slots",)),
            "slots": steps.get("slots", {}), "workflows": _workflows(),
            "components": load_components(GEAR)}


def _known_step(step: dict) -> dict:
    """A step type with the keys tao-khai's checker refuses taken out."""
    known = _without(step, REFUSED["steps.yaml, a step type"])
    if "options" in step:
        known["options"] = {name: _without(option, REFUSED["steps.yaml, an option"])
                            for name, option in step["options"].items()}
    return known


def _known_entry() -> dict:
    """The gear's entry with the keys tao-khai's checker refuses taken out."""
    whole = _without(_entry(), REFUSED["the gear's entry"])
    whole["gear"] = _without(whole["gear"], REFUSED["gear.yaml"])
    whole["steps"] = {name: _known_step(step) for name, step in whole["steps"].items()}
    whole["workflows"] = {name: _without(config, REFUSED["a workflow"])
                          for name, config in whole["workflows"].items()}
    return whole


def _declarations() -> Declarations:
    entry = _known_entry()
    return Declarations.model_validate({"gears": {entry["gear"]["name"]: entry}})

def _gear_step_types():
    """The step types this repo declares: the installed ones without the engine's own
    (``run_code``, ``evaluate_predictions`` — ``khai.core.cv.workflows.engine``), which every image
    runs and no gear declares."""
    return {name: entry for name, entry in _declarations().step_types().items()
            if name not in ENGINE_ENTRY["steps"]}



def _plain(schema):
    """A JSON Schema without its descriptions and defaults (what a class's docstrings add)."""
    if isinstance(schema, list):
        return [_plain(item) for item in schema]
    if not isinstance(schema, dict):
        return schema
    return {key: _plain(value) for key, value in schema.items() if key not in ("description", "default")}


def test_the_documents_validate():
    assert _declarations().gears


def test_the_checker_refuses_exactly_the_recorded_keys():
    whole = _entry()
    step_keys = {key for step in whole["steps"].values() for key in step}
    option_keys = {key for step in whole["steps"].values()
                   for option in step.get("options", {}).values() for key in option}
    option_fields = {field.alias or name for name, field in OptionSpec.model_fields.items()}
    workflow_keys = {key for config in whole["workflows"].values() for key in config}
    refused = {
        "gear.yaml": sorted(set(whole["gear"]) - set(GearDeclaration.model_fields)),
        "steps.yaml, a step type": sorted(step_keys - set(StepType.model_fields)),
        "steps.yaml, an option": sorted(option_keys - option_fields),
        "a workflow": sorted(workflow_keys - set(Workflow.model_fields)),
        "the gear's entry": sorted(set(whole) - set(GearEntry.model_fields)),
    }
    assert refused == REFUSED
    # the entry passes the checker; a workflow as written does only without its refused keys
    Declarations.model_validate({"gears": {"model_gear": whole}})
    for workflow_id, config in whole["workflows"].items():
        Workflow.check(_without(config, REFUSED["a workflow"]), workflow_id)
        if set(config) & set(REFUSED["a workflow"]):
            with pytest.raises(ValueError, match="Extra inputs are not permitted"):
                Workflow.check(config, workflow_id)


def test_a_workflows_result_is_a_decision_this_image_registers_with_no_point():
    """``result`` names the component the engine runs once, when the workflow's run has ended:
    a decision of this image that answers no decision point, declared in ``components.yaml``
    with no operation."""
    named = {workflow_id: config["result"] for workflow_id, config in _workflows().items() if "result" in config}
    assert named == RESULTS
    components = load_components(GEAR)
    points = {declared["component"] for declared in _yaml(GEAR / "gear.yaml")["decisions"].values()}
    for component in named.values():
        assert DECISIONS[component]["point"] is None and component not in points
        assert components[component]["operation"] is None


# ---- gear.yaml (spec 5.4) -------------------------------------------------------------------------
def test_the_gear_says_what_it_works_on_and_what_a_stage_of_it_runs():
    gear = _yaml(GEAR / "gear.yaml")
    assert (gear["name"], gear["addresses"], gear["workflow"]) == ("model_gear", ["system"], "compress")
    assert gear["workflow"] in _workflows()
    assert gear["state"] == ["search_history"]
    assert gear["guide"].strip() and "student" in gear["guide"]


def test_the_gear_gives_each_of_its_stop_causes_a_contract_reason():
    """The gear's causes are its own text (``gear/names``); tao-khai reports the reason the gear
    declares for each and refuses an engine cause or an unknown reason there."""
    stops = _yaml(GEAR / "gear.yaml")["stops"]
    assert stops == {
        "pareto_converged": "no_gain",
        "accuracy_drop_exceeded": "no_gain",
        "deployment_met": "target_met",
    }
    assert set(stops) == set(STOP_CAUSES) and not set(stops) & set(StopCause.values())
    assert GearDeclaration.model_validate(_yaml(GEAR / "gear.yaml")).stops == stops


def test_the_gears_defaults_are_what_tao_khai_held_for_it_and_fit_their_schema():
    defaults = _yaml(GEAR / "gear.yaml")["defaults"]
    assert set(defaults) == {"values", "schema"} and defaults["values"] == WAS_DEFAULTS
    validate_schema(defaults["schema"])
    validate_json(defaults["values"], defaults["schema"])
    assert sum(defaults["values"]["budget_splits"].values()) == pytest.approx(1)
    for broken in ({**WAS_DEFAULTS, "student_id_chars": 0}, {**WAS_DEFAULTS, "budget_splits": {"other": 1}}):
        with pytest.raises(ValueError):
            validate_json(broken, defaults["schema"])


def test_the_gears_result_is_the_chosen_student():
    """``result`` is the gear's part of a stage result, beside what every stage result carries
    (status, metrics, checkpoint, report)."""
    result = _yaml(GEAR / "gear.yaml")["result"]
    validate_schema(result)
    assert set(result["properties"]) == {"student"}
    validate_json({"student": {"model_id": "siglip2-s"}}, result)
    validate_json({}, result)
    with pytest.raises(ValueError):
        validate_json({"student": {}}, result)


def test_each_decision_point_carries_its_answer_schema_and_its_guide():
    """``answer`` is the schema of tao-khai's answer class for the point, while tao-khai still
    holds it; ``guide`` is the text the gear agent reads before it answers."""
    decisions = _yaml(GEAR / "gear.yaml")["decisions"]
    for point, declared in decisions.items():
        assert set(declared) == {"component", "summary", "guide", "answer"}, point
        assert declared["guide"].strip() and declared["summary"].strip(), point
        validate_schema(declared["answer"])
        assert _plain(declared["answer"]) == _plain(json_schema(ANSWERS[point])), point


# ---- steps.yaml: option types and layouts ---------------------------------------------------------
def test_no_option_uses_a_named_type_of_one_gear():
    """An option with a closed set of values is ``text`` with ``choices`` (the values tao-khai's
    named type had); one with a structure carries its JSON Schema (the named type's)."""
    steps = _yaml(GEAR / "steps.yaml")
    used = {option["type"] for step in steps.values() for option in step.get("options", {}).values()}
    assert not used & GEAR_TYPES and used <= set(TYPES)
    choices = {
        ("train", "data"): ["selection", "training"],
        ("distill", "mode"): ["short", "full"],
        ("search_student", "strategy"): list(Strategy.values()),
        ("quantize", "precision"): list(QuantizedPrecision.values()),
    }
    for (step, option), values in choices.items():
        declared = steps[step]["options"][option]
        assert (declared["type"], declared["choices"]) == ("text", values), (step, option)
    space, actions = steps["search_student"]["options"]["space"], steps["fit"]["options"]["actions"]
    assert space["type"] == "object" and _plain(space["schema"]) == _plain(json_schema(SearchSpace))
    rungs = {"type": "string", "enum": [rung.value for rung in FIT_RUNGS]}
    fit_actions = {"type": "array", "items": rungs, "minItems": 1, "uniqueItems": True}
    assert actions["type"] == "texts" and _plain(actions["schema"]) == fit_actions


def test_a_step_type_has_a_build_list_or_a_layout_this_image_registers():
    steps = _without(_yaml(GEAR / "steps.yaml"), ("slots",))
    assert {name: step["layout"] for name, step in steps.items() if "layout" in step} == LAYOUTS
    assert not [name for name, step in steps.items() if "layout" in step and "build" in step]
    assert {name for name, step in steps.items() if "layout" not in step and "build" not in step} == {"fit"}
    assert set(LAYOUTS.values()) <= set(DECISIONS)


def test_each_step_type_validates():
    """Every step type of this gear validates as a ``StepType``; the six base operations carry an
    explicit ``gear: null`` (part of no gear) and the rest are filed under ``model_gear``."""
    gearless = {"train", "evaluate", "predict", "infer", "export", "keep_best", "checkpoint_measure"}
    for name, (gear, spec) in _gear_step_types().items():
        StepType.model_validate_json(json.dumps({**spec, "gear": gear}))
        assert gear == (None if name in gearless else "model_gear"), name


def _gear_document(root: Path) -> dict:
    """One plug-in's ``capabilities.gears`` entry, read the way ``describe`` reads it: ``gear.yaml``
    when the image is a gear of its own (a second image of a gear ships ``steps.yaml`` only), its
    ``steps.yaml`` and its ``workflows/`` — for the keys tao-khai's checker knows (``REFUSED``)."""
    gear = _yaml(root / "gear.yaml") if (root / "gear.yaml").is_file() else None
    workflows = {}
    folder = root / "workflows"
    if folder.is_dir():
        for path in sorted(folder.glob("*.yaml")):
            workflows[path.stem] = _without(_yaml(path), REFUSED["a workflow"])
    steps = _yaml(root / "steps.yaml")
    return {
        "gear": _without(gear, REFUSED["gear.yaml"]) if gear else None,
        "steps": {name: _known_step(step) for name, step in _without(steps, ("slots",)).items()},
        "slots": steps.get("slots", {}),
        "workflows": workflows,
    }


def _joined() -> Declarations:
    """This gear's declarations joined with the other installed stacks' ``gear/`` documents — the
    join the host's ``Offers`` reads off the describe documents (gears never import each other;
    they meet in the installed plug-ins). This repository's own ``gear/`` wins a name clash: it is
    the document under test."""
    gears = {}
    for plugin in active_plugins():
        if plugin.gear_root is not None:
            document = _gear_document(plugin.gear_root)
            name = (document["gear"] or {}).get("name") or plugin.name
            gears[name] = document
    gears.update(_declarations().gears)
    return Declarations.model_validate({"gears": gears})


def _step_names(node) -> set:
    """Every step type name a workflow config references, wherever it nests."""
    names = set()
    if isinstance(node, dict):
        if isinstance(node.get("step"), str):
            names.add(node["step"])
        for value in node.values():
            names |= _step_names(value)
    elif isinstance(node, list):
        for item in node:
            names |= _step_names(item)
    return names


def test_each_workflow_validates():
    """The full catalog check where every referenced step type is declared (every stack installed);
    a workflow naming a step of a gear that is not installed here gets the shape check alone — the
    joined catalog's rules are tao-khai's suites' check."""
    with installed(_joined()):
        catalog = step_catalog()
        for workflow_id, config in _declarations().workflows().items():
            if _step_names(config) <= set(catalog):
                check_workflow(deepcopy(config), f"workflow {workflow_id}")
            else:
                Workflow.check(config, workflow_id)


def test_compress_searches_the_catalog_unless_the_request_names_a_space():
    """The catalog search is the default of the workflow's own ``search_space`` setting, so a
    request needs the deployment only: the search step reads the default when the settings name
    no space, and the space a request names otherwise."""
    config = _workflows()["compress"]
    assert config["required_settings"] == ["deployment"]
    properties = settings_properties(_known_entry()["workflows"]["compress"])
    assert properties["search_space"]["default"] == {"method": "catalog"}
    # the setting's literal schema is the core ``SearchSpace`` model's (no drift):
    assert _plain(properties["search_space"]) == _plain(json_schema(SearchSpace))
    validate_json(properties["search_space"]["default"], _plain(json_schema(SearchSpace)))
    (propose,) = [step for step in config["round"] if step["step"] == "search_student"]
    assert propose["space"] == {"$setting": "search_space"}
    assert resolve(propose["space"], {}, properties) == {"method": "catalog"}
    named = {"method": "weight_sharing", "experimental": True}
    assert resolve(propose["space"], {"search_space": named}, properties) == named


# ---- build lists (spec 5.4) ----------------------------------------------------------------------
# The step types whose Jobs ``steps.yaml`` lays out. Every other step type of this gear has no
# ``build`` list on purpose: ``fit`` is not built (tao-khai fails ``not_implemented``); ``train``
# branches on its data source, its epochs and the model's facts; ``search_student`` checks its
# search method when the workflow is built; ``keep_pareto`` sends the search history without its
# last entry; ``quantize`` names its calibration for the precisions that calibrate only. The build
# grammar says none of these, so a layout decision lays them out (``LAYOUTS``).
BUILT = {"evaluate", "predict", "infer", "keep_best", "distill", "export", "checkpoint_measure"}


def _build_lists():
    """``{step type: its build list}`` for the step types that declare one."""
    return {
        name: spec["build"]
        for name, (_, spec) in _gear_step_types().items()
        if spec.get("build") is not None
    }


def test_the_build_lists_are_the_expected_ones():
    assert set(_build_lists()) == BUILT


def test_each_build_list_stays_inside_the_build_grammar():
    """tao-khai refuses a list that uses a form or field outside its build grammar when the step
    catalog loads (``declarations.check_build``; the grammar's table is the docstring of
    ``khai.harness.cv.runner.steps.build``). Beyond that, a list gives only the slots its step type
    declares and stops with known causes."""
    with installed(_declarations()):
        catalog = step_catalog()
    for name, entries in _build_lists().items():
        assert entries and catalog[name].build is not None, name
        for entry in entries:
            for slot in entry.get("give", {}):
                assert slot in catalog[name].gives, f"{name} gives {slot}, not declared in gives"
            for stop in entry.get("stop_if", []):
                if "cause" in stop:
                    assert stop["cause"] in {*StopCause.values(), *STOP_CAUSES}, name


def test_a_build_list_outside_the_grammar_is_refused():
    """The check above is tao-khai's: one unknown form in one of this gear's lists and the step
    catalog does not load."""
    document = _declarations().model_dump()
    (gear,) = document["gears"].values()
    name = min(BUILT)
    entry = {**gear["steps"][name]["build"][0], "request": {"field": {"$no_such_form": "x"}}}
    gear["steps"][name] = {**gear["steps"][name], "build": [entry]}
    refused = pytest.raises(ValueError, match=rf"{name} build entry 0: unknown form \{{\$no_such_form")
    with refused, installed(document):
        step_catalog()


def _plan(state):
    """A plan in a round with every dataset role and a toy binding, in ``state``: its ``slots``
    and any of ``kpi``, ``scoring``, ``answerer``, ``patience``, ``round``, ``rounds``, ``trained``
    and ``kept``."""
    binding = SimpleNamespace(
        model="toy-model",
        pack="packs/toy",
        config={"lr": 0.01},
        options={},
        spec=SimpleNamespace(analyzer="analyze.toy-model.referring", failure_kinds=("miss",)),
    )
    plan = StepPlan(
        None,
        binding,
        checkpoint={"uri": "file:///start.pth"},
        datasets={role: {"uri": f"file:///{role}"} for role in Role.values()},
        kpi=deepcopy(state.get("kpi")),
        scoring=deepcopy(state.get("scoring")),
        snapshots={},
        answerer=state.get("answerer", Answerer.POLICY),
        patience=state.get("patience", 1),
        state_names=declarations().state_names(),
    )
    plan.part = "round"
    plan.round, plan.rounds = state.get("round", 0), state.get("rounds", 0)
    plan.slots.update(deepcopy(state.get("slots", {})))
    plan.trained = deepcopy(list(state.get("trained", ())))
    plan.kept = deepcopy(list(state.get("kept", ())))
    for name in plan.state_names:
        if state.get(name) is not None:
            plan.state[name] = deepcopy(state[name])
    return plan


def _laid_out(builder, entry, state):
    """What ``builder`` records for step ``entry`` on a fresh plan in ``state``, as JSON data."""
    plan = _plan(state)
    builder(plan, entry.get("id", entry["step"]), options(entry))
    recorded = {"steps": plan.steps, "slots": plan.slots, "sources": plan.sources,
                "kept": plan.kept, "search_history": plan.state.get("search_history") or [],
                "trained": plan.trained}
    return json.loads(json.dumps(recorded))


def _job(step_id, component, request, **more):
    """A step of the graph as ``StepPlan.add`` records it in a round."""
    return {"id": step_id, "component": component, "version": COMPONENT_VERSION, "input": request,
            **more, "part": "round"}


KPI = {
    "objectives": [{"task": "retrieval", "metric": "map", "direction": "maximize", "target": 0.9}],
    "guards": [{"metric": "latency_ms", "max": 20}],
}
KPI_STOP = {
    "all": [
        {"path": ["metrics", "map"], "op": "gte", "value": 0.9},
        {"path": ["metrics", "latency_ms"], "op": "lte", "value": 20},
    ],
    "reason": "kpi_target_reached",
}
SCORING = {"threshold": 0.5}
START = {"uri": "file:///start.pth"}
CANDIDATE = {"$from": "i1_train", "path": ["checkpoint"]}
STUDENT = {"$from": "pareto", "path": ["student"]}
STUDENTS = {"$from": "propose", "path": ["students"]}
ACCEPTED = {"$from": "baseline", "path": []}
EVALUATION = {"$from": "i1_score", "path": []}
SELECTED = {"$from": "i1_select", "path": ["sample_ids"]}
KEPT = {"$from": "i1_best", "path": ["accepted"]}
# (step entry, plan state, the Jobs the step adds, the slots and run state after it)
CASES = [
    *[
        (
            {"step": "checkpoint_measure", "deployment": {"device": "local", "runtime": "ort"}},
            {"kpi": kpi},
            [_job(
                "checkpoint_measure",
                "checkpoint.measure",
                {"schema_version": 1, "method": {"name": "local_gpu"},
                 "model": "toy-model", "pack": "packs/toy", "config": {"lr": 0.01},
                 "checkpoint": START, "dataset": {"uri": "file:///proxy"}, "dataset_role": "proxy",
                 "deployment": {"device": "local", "runtime": "ort"}, "guards": kpi.get("guards", [])},
                stop_if=[{"path": ["holds"], "op": "eq", "value": True, "reason": "deployment_met"}],
            )],
            {},
        )
        for kpi in (KPI, {"objectives": KPI["objectives"]})
    ],
    (
        {"step": "evaluate", "id": "score", "of": "candidate", "role": "benchmark"},
        {"slots": {"candidate": CANDIDATE}, "kpi": KPI, "scoring": SCORING},
        [
            _job(
                "score",
                "evaluate.toy-model",
                {"schema_version": 1, "checkpoint": CANDIDATE, "dataset": {"uri": "file:///benchmark"},
                 "dataset_role": "benchmark", "scoring": SCORING, "round": 0},
                stop_if=[KPI_STOP],
            )
        ],
        {"slots": {"evaluation": {"$from": "score", "path": []}}},
    ),
    (
        {"step": "evaluate", "stop_at_kpi": False},
        {"kpi": KPI},
        [
            _job(
                "evaluate",
                "evaluate.toy-model",
                {"schema_version": 1, "checkpoint": START, "dataset": {"uri": "file:///proxy"},
                 "dataset_role": "proxy", "round": 0},
            )
        ],
        {"slots": {"evaluation": {"$from": "evaluate", "path": []}}},
    ),
    (
        {"step": "predict"},
        {"scoring": SCORING},
        [
            _job(
                "predict",
                "predict.toy-model",
                {"schema_version": 1, "checkpoint": START, "dataset": {"uri": "file:///proxy"},
                 "scoring": SCORING, "round": 0},
            )
        ],
        {"slots": {"analysis_request": {"$from": "predict", "path": ["analysis_request"]}}},
    ),
    (
        {"step": "infer", "of": "student", "role": "mining_pool"},
        {"slots": {"student": STUDENT}, "scoring": SCORING},
        [
            _job(
                "infer",
                "infer.toy-model",
                {"schema_version": 1, "checkpoint": STUDENT, "dataset": {"uri": "file:///mining_pool"}},
            )
        ],
        {"slots": {"predictions": {"$from": "infer", "path": ["predictions"]}}},
    ),
    (
        {"step": "keep_best", "id": "best"},
        {"slots": {"accepted": ACCEPTED, "evaluation": EVALUATION}, "kpi": KPI, "kept": [KEPT]},
        [
            _job(
                "best",
                "select.checkpoint.best",
                {"schema_version": 1, "previous": ACCEPTED, "candidate": EVALUATION, "kpi": KPI},
            )
        ],
        {
            "slots": {
                "checkpoint": {"$from": "best", "path": ["checkpoint"], "else": START},
                "accepted": {"$from": "best", "path": ["evaluation"], "else": ACCEPTED},
            },
            "kept": [KEPT, {"$from": "best", "path": ["accepted"]}],
        },
    ),
    (
        {"step": "distill", "id": "short"},
        {"slots": {"students": STUDENTS}, "trained": [SELECTED]},
        [
            _job(
                "short",
                "student.distill",
                {"schema_version": 1, "model": "toy-model", "teacher": START, "students": STUDENTS,
                 "mode": "short", "qkd": False, "pool": {"uri": "file:///mining_pool"},
                 "trained": [SELECTED], "validation": {"uri": "file:///proxy"}},
            )
        ],
        {"slots": {"students": {"$from": "short", "path": ["students"], "else": STUDENTS}}},
    ),
    (
        {"step": "distill", "id": "full", "of": "student", "mode": "full", "qkd": True, "epochs": 3},
        {"slots": {"students": STUDENTS, "student": STUDENT}},
        [
            _job(
                "full",
                "student.distill",
                {"schema_version": 1, "model": "toy-model", "teacher": START, "student": STUDENT,
                 "mode": "full", "qkd": True, "pool": {"uri": "file:///mining_pool"}, "trained": [],
                 "validation": {"uri": "file:///proxy"}, "epochs": 3},
            )
        ],
        {"slots": {"student": {"$from": "full", "path": ["student"], "else": STUDENT},
                   "students": STUDENTS}},
    ),
    (
        {"step": "export", "of": "student"},
        {"slots": {"student": STUDENT}},
        [_job("export", "export.toy-model", {"schema_version": 1, "checkpoint": STUDENT})],
        {"slots": {"exported": {"$from": "export", "path": []}}},
    ),
]


def test_each_build_list_lays_out_its_jobs():
    """The generic builder turns each ``build`` list into the expected Jobs, slots and run state.
    (tao-khai's Python builders, which this test also ran while tao-khai carried them, never
    covered a step type of ``BUILT``: there is no recorded builder to compare with.)"""
    assert {entry["step"] for entry, _, _, _ in CASES} == BUILT
    with installed(_declarations()):
        for entry, state, steps, after in CASES:
            name = entry["step"]
            built = engine_steps.builder(name)
            assert built.__module__ == "khai.harness.cv.runner.steps.build", name
            recorded = _laid_out(built, entry, state)
            assert recorded["steps"] == steps, name
            slots = after.get("slots", {})
            assert {slot: recorded["slots"][slot] for slot in slots} == slots, name
            assert recorded["kept"] == after.get("kept", state.get("kept", [])), name
            assert recorded["search_history"] == [], name
