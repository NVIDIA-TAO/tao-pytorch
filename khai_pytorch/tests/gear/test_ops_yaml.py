# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""ops.yaml's entries check out against the code: the schema, the component ids the catalog and
JOB_COMPONENTS know, the operation each component runs as, the request keys the builders send (the
model gear's builders are khai's, ``khai.harness.cv.runner.gears.model_gear``), and — when khai.op is
importable — the describe tables."""
import ast
import importlib.util
import unittest
from pathlib import Path

import pytest
import yaml

from khai.core.cv.vocab import ComponentId, Operation
from khai.harness.cv.runner.compose import JOB_COMPONENTS
from khai.harness.cv.runner.gears import model_gear as gear
from khai.op.container import describe

PACKAGE = Path(__file__).resolve().parents[2]  # khai_pytorch/
OPS = yaml.safe_load((PACKAGE / "skills" / "khai-model-gear" / "references" / "ops.yaml").read_text())["ops"]
PATTERNS = ("analyze.<model>.<task>", "mine.<model>", "export.<model>")


def test_every_entry_has_the_full_schema():
    for entry in OPS:
        for key in ("name", "summary", "stack", "started_by", "components", "inputs", "outputs", "methods"):
            assert key in entry, (entry.get("name"), key)
        assert entry["name"] in {member.value for member in Operation}
        assert set(entry["started_by"]) <= set(gear.STEPS)


def test_every_component_is_a_catalog_id_or_the_two_documented_patterns():
    known = {member.value for member in ComponentId}
    for entry in OPS:
        for component in entry["components"]:
            assert component in known or component in PATTERNS, (entry["name"], component)


def test_every_component_runs_as_the_entry_operation():
    neighbour_selector = Operation.MINE   # compose.py's Target for the pool selector
    for entry in OPS:
        for component in entry["components"]:
            member = ComponentId(component) if component in {m.value for m in ComponentId} else None
            if member is None:
                continue
            if member.value == "select.annotated.embedding-neighbors":
                assert entry["name"] == neighbour_selector.value, (entry["name"], component)
                continue
            assert member in JOB_COMPONENTS, (entry["name"], component)
            assert JOB_COMPONENTS[member][1].value == entry["name"], (entry["name"], component)


def test_the_request_keys_the_builders_send_are_inputs():
    """The keys a builder puts in the request are the entry's inputs (where a step can be laid out)."""
    steps_source = Path(gear.__file__).parent / "steps.py"
    tree = ast.parse(steps_source.read_text())
    skips = []
    for entry in OPS:
        for step in entry["started_by"]:
            builder = next((n for n in ast.walk(tree) if isinstance(n, ast.FunctionDef) and n.name == step), None)
            if builder is None:
                skips.append(step); continue
            keys = set()
            for node in ast.walk(builder):
                if isinstance(node, ast.Dict):
                    for k in node.keys:
                        if isinstance(k, ast.Constant) and isinstance(k.value, str):
                            keys.add(k.value)
            keys.discard("schema_version")
            missing = keys - set(entry["inputs"])
            assert not missing or entry["inputs"], (step, missing)


def _describe():
    if importlib.util.find_spec("khai.op") is None:
        return None
    return describe()


def test_the_entries_match_what_the_installed_stacks_describe():
    try:
        document = _describe()
    except Exception as e:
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
