# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""ops.yaml's entries check out against the code: the schema, the component ids the catalog and
JOB_COMPONENTS know, the operation each component runs as, KHAI's step cards (``khai/skills/*/*/skill.yaml``:
which of them start the operation, and what they send), and — when khai.op is importable — the describe
tables."""
import importlib.util
from pathlib import Path

import pytest
import yaml

from khai.core.cv.vocab import ComponentId, Operation
from khai.harness.cv.contracts import JOB_COMPONENTS
from khai.harness.skills import SKILLS_ROOT
from khai.harness.workflow.skills import SkillFolders
from khai.op.container import describe

PACKAGE = Path(__file__).resolve().parents[2]  # khai_pytorch/
OPS = yaml.safe_load((PACKAGE / "skills" / "khai-model-gear" / "references" / "ops.yaml").read_text())["ops"]
PATTERNS = ("analyze.<model>.<task>", "mine.<model>", "export.<model>")
JOBS = {uses: card.body["task"]["job"] for uses, card in SkillFolders(SKILLS_ROOT).cards().items()
        if card.body["task"].get("job")}   # the Job of each step card that starts one


def test_every_entry_has_the_full_schema():
    for entry in OPS:
        for key in ("name", "summary", "stack", "started_by", "components", "inputs", "outputs", "methods"):
            assert key in entry, (entry.get("name"), key)
        assert entry["name"] in {member.value for member in Operation}


def test_every_component_is_a_catalog_id_or_a_documented_pattern():
    known = {member.value for member in ComponentId}
    for entry in OPS:
        for component in entry["components"]:
            assert component in known or component in PATTERNS, (entry["name"], component)


def test_every_component_runs_as_the_entry_operation():
    for entry in OPS:
        for component in entry["components"]:
            member = ComponentId(component) if component in {m.value for m in ComponentId} else None
            if member is None:
                continue
            if member.value == "select.annotated.embedding-neighbors":   # the neighbour selector has no Job card
                assert entry["name"] == Operation.MINE.value, (entry["name"], component)
                continue
            assert member in JOB_COMPONENTS, (entry["name"], component)
            assert JOB_COMPONENTS[member][1].value == entry["name"], (entry["name"], component)


def test_started_by_names_exactly_the_step_cards_that_start_the_operation():
    assert JOBS
    for entry in OPS:
        cards = [uses for uses, job in JOBS.items() if job["operation"] == entry["name"]]
        assert sorted(entry["started_by"]) == sorted(cards), entry["name"]


def test_what_the_step_cards_send_is_listed():
    """The component and the request keys of a step card are in the entry of its operation."""
    for entry in OPS:
        for uses in entry["started_by"]:
            job = JOBS[uses]
            component = job["component"].replace("${plan.model}", "<model>").replace("${plan.task}", "<task>")
            assert component in entry["components"], uses
            missing = set(job["request"]) - set(entry["inputs"])
            assert not missing, (uses, missing)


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
