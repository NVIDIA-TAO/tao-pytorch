# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""``gear/components.yaml``: the file is what its generator writes from the gear's request and
result classes (``khai_pytorch.contracts``) and the registered decisions, it declares the components this image runs — every
one a step of this repository calls, and the two the deploy image's step types call — and no
other image's, and the request each ``build`` entry writes — a declared list's and a layout's —
has the shape its component's request schema asks for."""

import importlib.util
import json
from copy import deepcopy
from pathlib import Path

import pytest
import yaml
from khai.core.cv.schema.mining import MiningScoreRequest
from khai.core.cv.workflows.declarations import Declarations, load_components
from khai.core.validation import validate_json, validate_schema
from khai.op.plugins import Registries
from khai.op.plugins import active as active_plugins
from khai_pytorch.gear.decisions import DECISIONS
from khai_pytorch.gear.decisions.layout.quantize import layout_quantize
from khai_pytorch.gear.decisions.layout.students import (
    layout_keep_pareto,
    layout_search_student,
    layout_student_eval,
)
from khai_pytorch.ops.operations import OPERATION_COMPONENTS
from khai_pytorch.ops.plugin import PACK_BACKED, PLUGIN

PACKAGE = Path(__file__).resolve().parents[2]
GEAR = PACKAGE / "gear"
GENERATOR = PACKAGE / "scripts" / "make_components.py"
COMPONENTS = load_components(GEAR)
# what tao-khai's own component table held for the Job components before they left tao-khai
# (``fixtures/make_tao_core_rules.py``)
WAS_JOBS = json.loads((Path(__file__).resolve().parent / "fixtures" / "tao_core_rules.json").read_text())["job_components"]
STEPS = yaml.safe_load((GEAR / "steps.yaml").read_text())
ENGINE = {"select.checkpoint.best"}  # tao-khai's own component: any step's list may call it
# The Job components this image runs for step types the deploy image declares (``check_deployment``,
# ``student_eval``): they take a checkpoint, which only this image can load.
FOR_DEPLOY_STEPS = {"student.evaluate"}
# What the deploy image declares: the component its own plug-in runs.
DEPLOY_IMAGE = {"student.compile", "student.check-deployment"}
REFERENCE = "<a reference>"


def _generator():
    spec = importlib.util.spec_from_file_location("make_components", GENERATOR)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _is_reference(value) -> bool:
    """Whether a request value is a build-grammar reference (``{$form: operand}``)."""
    return isinstance(value, dict) and any(str(key).startswith("$") for key in value)


def _holds_reference(value) -> bool:
    """Whether a request value is, or holds somewhere inside, a reference."""
    if _is_reference(value):
        return True
    items = value.values() if isinstance(value, dict) else value if isinstance(value, list) else ()
    return any(_holds_reference(item) for item in items)


def _option_names(key: str, step: dict) -> list[str]:
    """The field names a request key stands for: itself, or each choice of the option a
    ``{option}`` placeholder names."""
    if not (key.startswith("{") and key.endswith("}")):
        return [key]
    return list(step["options"][key[1:-1]]["choices"])


def request_shapes(entry: dict, step: dict):
    """Every literal request ``entry`` writes, with ``REFERENCE`` where a value holds a
    reference, and the fields that hold one (their values are known only when the graph is
    built)."""
    shapes = [({}, set())]
    for key, value in entry["request"].items():
        grown = []
        for name in _option_names(key, step):
            for shape, references in shapes:
                held = REFERENCE if _holds_reference(value) else deepcopy(value)
                marked = references | {name} if _holds_reference(value) else references
                grown.append(({**shape, name: held}, marked))
        shapes = grown
    return shapes


def fits(shape: dict, references: set, schema: dict) -> None:
    """``shape`` fits ``schema``: every field is one the schema allows, every required field is
    written and every literal value is valid; a field that holds a reference is checked for its
    name only. ``ValueError`` otherwise."""
    relaxed = deepcopy(schema)
    for name in references & set(relaxed.get("properties", {})):
        relaxed["properties"][name] = {}
    validate_json(shape, relaxed)


def _declared_entries():
    """``(step type, step, entry)`` for every build entry that names a component literally."""
    for name, step in STEPS.items():
        for entry in step.get("build", []):
            if isinstance(entry["component"], str):
                yield name, step, entry


def test_the_file_is_what_the_generator_writes():
    assert (GEAR / "components.yaml").read_text() == _generator().rendered()
    assert (GEAR / "schemas.yaml").read_text() == _generator().rendered_schemas()


def test_a_decision_component_carries_the_schemas_the_plug_in_registers():
    decided = {component for component, declared in COMPONENTS.items() if declared["operation"] is None}
    assert decided == set(DECISIONS)
    for component in decided:
        declared = COMPONENTS[component]
        assert set(declared) == {"operation", "summary", "request", "result"} and declared["summary"], component
        assert declared["request"] == DECISIONS[component]["input_schema"], component
        assert declared["result"] == DECISIONS[component]["output_schema"], component


def test_a_job_component_names_an_operation_this_image_offers_and_what_its_job_carries():
    """``operation`` and ``uses`` are what tao-khai's ``JOB_COMPONENTS`` held for the component
    before the table left tao-khai (``fixtures/tao_core_rules.json``)."""
    offered = set(PLUGIN.operations)
    jobs = {
        component: declared for component, declared in COMPONENTS.items()
        if declared["operation"] and not declared.get("bound")
    }
    assert set(jobs) == {"student.distill", "student.quantize", "checkpoint.measure"} | FOR_DEPLOY_STEPS
    for component, declared in jobs.items():
        assert set(declared) == {"operation", "uses", "summary", "request", "result"}, component
        assert declared["operation"] in offered and declared["summary"], component
        validate_schema(declared["request"])
        validate_schema(declared["result"])
        old_id = "student.check-deployment" if component == "checkpoint.measure" else component
        assert {"operation": declared["operation"], "uses": declared["uses"]} == WAS_JOBS[old_id], component


def test_every_job_component_declared_is_one_this_plug_in_runs():
    """A component is declared by the repository whose image runs it: its operation is one of
    the plug-in's, and its name is one the plug-in registers a Job component under (the
    pack-backed table; a decision component is checked against ``DECISIONS`` above)."""
    offered = {str(operation) for operation in PLUGIN.operations}
    registered = set(PACK_BACKED)
    jobs = {
        component: declared for component, declared in COMPONENTS.items()
        if declared["operation"] and not declared.get("bound")
    }
    assert set(jobs) == registered
    for component, declared in jobs.items():
        assert declared["operation"] in offered, component
        _, module = PACK_BACKED[component]
        assert declared["uses"]["methods"] == [module], component


def test_a_job_for_a_bound_operation_resolves_its_component_through_the_providers():
    """A Job carries ``options.component`` = ``<operation>.<model>`` and asks the registered
    providers for it (``jobs.component``); a bound operation the table lacks answers nothing —
    ``infer.siglip2-pas`` raised ``unknown_id`` on the run before ``InferOp`` was registered."""
    registries = Registries()
    PLUGIN.register(registries)
    bound = {
        declared["operation"] for declared in COMPONENTS.values()
        if declared.get("bound") and declared["operation"]
    }
    jobs = set(OPERATION_COMPONENTS)
    assert jobs <= bound  # the rest of ``bound`` runs as a flow under a script command
    for operation in jobs:
        job = {"operation": operation, "model": "siglip2-pas", "pack": "siglip2-pas", "config": {},
               "options": {"component": f"{operation}.siglip2-pas"}}
        found = next((candidate for provider in registries.components for candidate in provider(job)
                      if candidate.descriptor.id == job["options"]["component"]), None)
        assert found is not None, operation


def test_no_component_is_declared_by_another_image_too():
    """The deploy image declares what it runs, and nothing this image declares; with another
    stack installed beside this one, tao-khai's join of their declarations finds no component
    twice."""
    assert not set(COMPONENTS) & DEPLOY_IMAGE
    entries = {"model": {"components": COMPONENTS}}
    for plugin in active_plugins():
        if plugin.gear_root is not None and plugin.gear_root != GEAR:
            entries[plugin.name] = {"components": load_components(plugin.gear_root)}
    joined = Declarations.model_validate({"gears": entries}).components()
    assert set(COMPONENTS) <= set(joined)
    twice = {"gears": {**entries, "copy": {"components": {"student.distill": COMPONENTS["student.distill"]}}}}
    with pytest.raises(ValueError, match="'student.distill' is declared twice"):
        Declarations.model_validate(twice).components()


def test_every_literal_component_of_a_build_entry_is_declared_or_the_engines():
    called = {entry["component"] for _, _, entry in _declared_entries()}
    assert called - ENGINE == {"student.distill", "checkpoint.measure"}
    assert called - ENGINE <= set(COMPONENTS)


def test_each_build_entry_writes_a_request_of_its_components_shape():
    checked = 0
    for name, step, entry in _declared_entries():
        if entry["component"] in ENGINE:
            continue
        schema = COMPONENTS[entry["component"]]["request"]
        for shape, references in request_shapes(entry, step):
            fits(shape, references, schema)
            checked += 1
    assert checked >= 2  # distill once per ``of`` choice


def test_the_shape_check_refuses_the_request_quantize_used_to_write():
    """The defect this check exists for: ``student`` is not a field of the quantizer's request,
    which requires ``pack`` and ``checkpoint``."""
    schema = COMPONENTS["student.quantize"]["request"]
    entry = {"request": {"schema_version": 1, "model": {"$binding": "model"}, "student": {"$slot": "student"},
                         "precision": {"$option": "precision"},
                         "calibration": {"$dataset": {"$option": "calibrate_on"}}}}
    (shape, references), = request_shapes(entry, STEPS["quantize"])
    with pytest.raises(ValueError):
        fits(shape, references, schema)


def test_a_give_path_is_a_field_of_the_components_result():
    """A slot reads a path of the result: its first part is a property the result schema has
    (the whole result needs none)."""
    for name, step, entry in _declared_entries():
        if entry["component"] in ENGINE:
            continue
        properties = COMPONENTS[entry["component"]]["result"].get("properties", {})
        for path in entry.get("give", {}).values():
            for part in _option_names(path[0], step) if path else ():
                assert part in properties, (name, path)


def test_a_layouts_entries_write_requests_of_their_components_shape():
    """The lists the layouts return call this image's search, pick, quantizer and student
    evaluator: their requests fit too (the quantizer's calibration rule is ``QuantizeRequest``'s,
    checked on built requests in ``test_layout_quantize``)."""
    state = {"defaults": {"student_id_chars": 48}, "binding": {"family": ["teacher-s"]},
             "search_history": [{"$from": "i1_score", "path": ["scores"]}, {"$from": "i2_score", "path": ["scores"]}]}
    document = {"schema_version": 1, "step_id": "propose", "state": state}
    search = layout_search_student({**document, "options": {"space": {"method": "catalog"}}})
    pick = layout_keep_pareto({**document, "options": {}})
    quantized = [layout_quantize({**document, "options": {"precision": precision}})
                 for precision in ("int8", "fp8", "fp16")]
    scored = [layout_student_eval({**document, "options": {"of": of}}) for of in ("students", "student")]
    assert {layout["build"][0]["component"] for layout in scored} == {"student.evaluate"}
    for layout in (search, pick, *quantized, *scored):
        (entry,) = layout["build"]
        (shape, references), = request_shapes(entry, {})
        fits(shape, references, COMPONENTS[entry["component"]]["request"])


def test_the_score_request_is_the_shared_contract_the_sender_writes():
    """``model.score``'s request is tao-khai's ``MiningScoreRequest`` (declared once): a real
    score request parses, and a policy that is not a complete ``HybridMiningParams`` is refused
    here instead of inside the score script."""
    reference = {"uri": "artifacts://cache/object", "sha256": "a" * 64, "schema": "dataset-snapshot"}
    policy = {"max_samples": 100, "neighbors_per_query": 5, "candidate_multiplier": 10,
              "min_similarity": 0.8, "hard_min_similarity": 0.6, "similarity_step": 0.05,
              "duplicate_similarity": 0.995, "exploration_fraction": 0.3,
              "diversity_weight": 0.2, "chunk_size": 256}
    request = {"schema_version": 1, "checkpoint": dict(reference), "dataset": dict(reference),
               "pool": dict(reference),
               "options": {"query_sample_ids": ["q1"], "policy": dict(policy), "exclude": ["t9"]}}
    MiningScoreRequest.check(request)
    for wrong in (
        {**request, "schema_version": 2},
        {**request, "options": {**request["options"], "policy": {"min_similarity": 0.5}}},
        {**request, "options": {**request["options"], "policy": {**policy, "hard_min_similarity": 0.9}}},
    ):
        with pytest.raises(ValueError):
            MiningScoreRequest.check(wrong)
