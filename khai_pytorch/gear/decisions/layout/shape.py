# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""What every layout decision shares: the step it lays out (``Step``, read from the decision's
input), the decision it returns (``laid_out``) and the JSON Schemas of both.

Input: ``{"schema_version", "step_id", "options", "state"}`` — the step's id, its options after
defaults and the plan state the engine passes. A layout's input schema requires what the rule
reads and allows the rest. Decision: ``{"schema_version", "build", "state"}`` — the step's
``build`` list (the build grammar) and the gear state the step sets, stored before the list is
resolved; ``state`` carries only names a gear declares under ``gear.yaml`` ``state:``.
"""

from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from typing import Any

from khai.core.cv.api import SCHEMA_VERSION

ENTRY = {
    "type": "object",
    "description": "One build entry (the build grammar): one Job the step adds to the plan.",
    "required": ["component"],
    "additionalProperties": False,
    "properties": {
        "component": {"description": "The component: an id or a reference."},
        "request": {"description": "The Job input: a mapping of fields, or one reference."},
        "id": {"type": "string", "minLength": 1, "description": "A helper Job's id suffix."},
        "stop_if": {"type": "array", "items": {"type": "object"}},
        "give": {"type": "object", "additionalProperties": {"type": "array"}},
        "record": {
            "type": "object",
            "description": "Run-state list -> the path of the entry's result it appends.",
            "additionalProperties": {"type": "array"},
        },
    },
}


@dataclass(frozen=True)
class Step:
    """The step a layout lays out: its id, its options after defaults and the plan state."""

    id: str
    options: Mapping[str, Any]
    state: Mapping[str, Any]


def step_of(request: Mapping[str, Any]) -> Step:
    """The step of a layout decision's input."""
    return Step(request["step_id"], request["options"], request["state"])


def laid_out(build: Sequence[Mapping[str, Any]], state: Mapping[str, Any]) -> dict[str, Any]:
    """A layout decision: the step's ``build`` list and the gear state it sets."""
    return {"schema_version": SCHEMA_VERSION, "build": list(build), "state": dict(state)}


def whole_result(reference: Any) -> bool:
    """Whether ``reference`` links a step's whole result (``{"$from": step, "path": []}``)."""
    return isinstance(reference, Mapping) and "$from" in reference and not reference.get("path")


@dataclass(frozen=True)
class Members:
    """The members of an input object a rule reads (name -> its schema): the ones it needs and
    the ones it reads when they are there.
    """

    required: Mapping[str, Any] = field(default_factory=dict)
    optional: Mapping[str, Any] = field(default_factory=dict)


def _members(members: Members) -> dict[str, Any]:
    """An object schema with the ``members`` a rule reads; any other member is allowed."""
    properties = {**members.required, **members.optional}
    return {"type": "object", "required": list(members.required), "properties": properties}


def input_schema(options: Members, state: Members) -> dict[str, Any]:
    """The input schema of a layout that reads ``options`` and ``state``: what it needs is
    required, anything else the engine passes is allowed.
    """
    return {
        "type": "object",
        "required": ["schema_version", "step_id", "options", "state"],
        "additionalProperties": False,
        "properties": {
            "schema_version": {"const": SCHEMA_VERSION},
            "step_id": {"type": "string", "minLength": 1},
            "options": _members(options),
            "state": _members(state),
        },
    }


def output_schema(state: Mapping[str, Any]) -> dict[str, Any]:
    """The decision schema of a layout that may set the gear state ``state`` (name -> its schema)
    and nothing else.
    """
    return {
        "type": "object",
        "required": ["schema_version", "build", "state"],
        "additionalProperties": False,
        "properties": {
            "schema_version": {"const": SCHEMA_VERSION},
            "build": {"type": "array", "minItems": 1, "items": ENTRY},
            "state": {"type": "object", "additionalProperties": False, "properties": dict(state)},
        },
    }


__all__ = [
    "ENTRY",
    "Members",
    "Step",
    "input_schema",
    "laid_out",
    "output_schema",
    "step_of",
    "whole_result",
]
