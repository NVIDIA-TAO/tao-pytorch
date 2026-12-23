# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""The KPI & Config checker's branch (``khai.core.cv.vocab.Branch``) says what is unmet
(``task_unmet``, ``system_unmet``) or ``stop``; it used to name the gear to run next
(``data_gear``, ``model_gear``). Nothing this gear declares or decides uses a branch value, old
or new: a gear is named only as a gear (``gear.yaml`` ``name``, a step type's ``gear``), and what
the gear works on is its ``addresses``. The value set is read from tao-khai, so these tests pass
with either."""

import ast
import re
from pathlib import Path

import yaml
from khai.core.cv.vocab import Branch
from khai.core.cv.workflows.declarations import load_components
from khai_pytorch.gear.decisions import DECISIONS

PACKAGE = Path(__file__).resolve().parents[2]
GEAR = PACKAGE / "gear"
UNMET = "_unmet"  # a branch that reports what is unmet: ``<what a gear addresses>_unmet``
RETIRED = {"data_gear", "model_gear"}  # the branch values that named a gear
STOP = "stop"  # also a fit ladder action and a word of the guides: never a branch here
BRANCHES = (RETIRED | set(Branch.values())) - {STOP}
# Where a gear's name is the gear's own: ``gear.yaml`` ``name`` and a step type's ``gear``.
OWN_NAME = re.compile(r"^(gear\.yaml/name|steps\.yaml/[a-z_]+/gear)$")


def _documents() -> dict:
    """Everything the gear declares or registers, by name: its YAML files and the JSON Schemas
    of its decisions."""
    files = [GEAR / "gear.yaml", GEAR / "steps.yaml", GEAR / "components.yaml",
             *sorted((GEAR / "workflows").glob("*.yaml")),
             *sorted((PACKAGE / ".agents" / "skills").rglob("*.yaml"))]
    documents = {path.name: yaml.safe_load(path.read_text()) for path in files}
    documents["components.yaml"] = load_components(GEAR)
    for component, registered in DECISIONS.items():
        documents[f"decision {component}"] = [registered["input_schema"], registered["output_schema"]]
    return documents


def _texts(value, where):
    """``(path, text)`` of every string in ``value``: keys and leaves."""
    if isinstance(value, dict):
        for key, item in value.items():
            yield f"{where}/{key}", str(key)
            yield from _texts(item, f"{where}/{key}")
    elif isinstance(value, list):
        for item in value:
            yield from _texts(item, where)
    elif isinstance(value, str):
        yield where, value


def _branch_words(text: str) -> set:
    return set(re.findall(r"[a-z0-9_]+", text.lower())) & BRANCHES


def test_the_value_set_is_tao_khais():
    values = set(Branch.values())
    assert STOP in values and len(values) == 3
    assert values - {STOP} in ({"task_unmet", "system_unmet"}, RETIRED)


def test_the_gear_addresses_what_a_branch_reports_unmet():
    """With the branches that say what is unmet, the gear addresses one of them (``system``:
    the ``system_unmet`` branch); with the ones that named a gear, the branch was this gear's
    name."""
    gear = yaml.safe_load((GEAR / "gear.yaml").read_text())
    assert gear["addresses"] == ["system"]
    reported = {value.removesuffix(UNMET) for value in Branch.values() if value.endswith(UNMET)}
    if reported:
        assert set(gear["addresses"]) <= reported
    else:
        assert gear["name"] in set(Branch.values())


def test_no_declaration_schema_or_guide_uses_a_branch_value():
    found = [(path, sorted(_branch_words(text)))
             for name, document in _documents().items()
             for path, text in _texts(document, name) if _branch_words(text)]
    assert [path for path, _ in found if not OWN_NAME.match(path)] == []
    assert [path for path, _ in found] == ["gear.yaml/name"]  # the gear's own name, nothing else


def test_no_rule_names_a_branch_value():
    """No string of the gear's rules (``gear/``) holds a branch value or a retired one."""
    sources = sorted(GEAR.rglob("*.py"))
    assert sources
    for source in sources:
        strings = [node.value for node in ast.walk(ast.parse(source.read_text()))
                   if isinstance(node, ast.Constant) and isinstance(node.value, str)]
        named = [text for text in strings if _branch_words(text)]
        assert named == [], source.relative_to(PACKAGE)
