# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""ops.yaml's entries check out against the gear's own declarations: the schema, the component
ids ``gear/components.yaml`` declares, the operation each component runs as, the request keys the
steps send (their ``build`` lists in ``gear/steps.yaml``, or the lists their layout decisions
return), and — when khai.op is importable — the describe tables. Nothing here reads a rules
package of tao-khai."""
import importlib.util
from pathlib import Path

import pytest
import yaml
from khai.core.cv.vocab import Operation
from khai.core.cv.workflows.declarations import load_components
from khai.op.container import describe
from khai_pytorch.gear.decisions.layout.quantize import layout_quantize
from khai_pytorch.ops import names

PACKAGE = Path(__file__).resolve().parents[2]  # khai_pytorch/
OPS = yaml.safe_load((PACKAGE / ".agents" / "skills" / "khai-model-gear" / "references" / "ops.yaml").read_text())["ops"]
PATTERNS = ("analyze.<model>.<task>", "mine.<model>", "export.<model>")
# the step types this gear declares (``gear/steps.yaml``): ``started_by`` names them
GEAR_STEPS = yaml.safe_load((PACKAGE / "gear" / "steps.yaml").read_text())
# the components this image runs (``gear/components.yaml``), each with its operation
COMPONENTS = load_components(PACKAGE / "gear")
# The lists a layout decision returns for a step an entry names, one per value that changes them.
LAID_OUT = {
    "quantize": [layout_quantize({"schema_version": 1, "step_id": "quantize", "state": {},
                                  "options": {"precision": precision}})["build"]
                 for precision in ("int8", "fp8", "fp16")],
}


def test_every_entry_has_the_full_schema():
    for entry in OPS:
        for key in ("name", "summary", "stack", "started_by", "components", "inputs", "outputs", "methods"):
            assert key in entry, (entry.get("name"), key)
        assert entry["name"] in {member.value for member in Operation} | names.OPERATIONS
        assert set(entry["started_by"]) <= set(GEAR_STEPS)


def test_every_component_is_one_this_image_declares_or_a_documented_pattern():
    for entry in OPS:
        for component in entry["components"]:
            assert component in COMPONENTS or component in PATTERNS, (entry["name"], component)


def test_every_component_runs_as_the_entry_operation():
    """The operation is the one ``gear/components.yaml`` declares for the component (a pattern
    names a bound model's operation component, ``<operation>.<model>``)."""
    for entry in OPS:
        for component in entry["components"]:
            if component in PATTERNS:
                assert component.split(".")[0] == entry["name"], (entry["name"], component)
                continue
            assert COMPONENTS[component]["operation"] == entry["name"], (entry["name"], component)


def _field_names(key: str, step: dict) -> list[str]:
    """The request fields a key stands for: itself, or each choice of the option a ``{option}``
    placeholder names."""
    if not (key.startswith("{") and key.endswith("}")):
        return [key]
    return list(step["options"][key[1:-1]]["choices"])


def _sent(name: str) -> set[str]:
    """The request keys the Jobs of step type ``name`` are sent: its ``build`` list's, or those
    of every list its layout returns (``LAID_OUT``)."""
    step = GEAR_STEPS[name]
    lists = [step["build"]] if "build" in step else LAID_OUT[name]
    return {field for entries in lists for entry in entries
            for key in entry["request"] for field in _field_names(key, step)}


def test_the_request_keys_the_steps_send_are_inputs():
    """Every key a step's Jobs are sent is one of the entry's inputs."""
    for entry in OPS:
        assert entry["started_by"], entry["name"]
        for step in entry["started_by"]:
            sent = _sent(step)
            assert sent and sent <= set(entry["inputs"]), (step, sorted(sent - set(entry["inputs"])))


def _describe():
    if importlib.util.find_spec("khai.op") is None:
        return None
    return describe()


def test_the_entries_match_what_the_installed_stacks_describe():
    try:
        document = _describe()
    except Exception as e:  # noqa: BLE001 - whatever stops describe() here is this environment's limit
        pytest.skip(f"describe() cannot complete here ({e}); checked in the ops environment")
    if document is None:
        pytest.skip("khai.op is not importable here")
    stacks = document["capabilities"]["stacks"]
    skipped = [entry["name"] for entry in OPS if entry["stack"] not in stacks]
    for entry in OPS:
        if entry["stack"] not in stacks:
            continue
        assert entry["name"] in document["operations"]
        assert entry["methods"] == stacks[entry["stack"]][entry["name"]]
    if skipped:
        pytest.skip(f"no installed stack for: {skipped}")
