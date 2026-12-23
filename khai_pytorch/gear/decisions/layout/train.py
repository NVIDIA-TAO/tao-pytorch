# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""The layout of the ``train`` step (component ``model.train.layout``), a pure rule: one Job of
the bound model's ``train`` from the ``of`` slot, validated on a role, on a training role or on a
mined selection; ``tuning`` applies a trial's ``hyperparameters``.

A ``build`` template cannot say it, so it is code: the request has one of two data sources; the
epochs are the option, or the iteration's settled ones; a model that has no ``train``, or takes no
per-experiment epochs, refuses the workflow; and on mined samples the step trains on the slot the
gear that mines names.

``train`` is part of no gear, so it imports and names nothing of the gear that mines. It reads the
run state that gear declares under ``gear.yaml`` ``state:`` and sets none:

==========================  ======================================================================
``selection_source``        ``{"slot", "step"}``: the slot that holds the selection to train on
                            (every sample mined so far, joined by the gear that mines) and the id
                            of the step that gave it. Unset: no gear mined a selection, the step
                            trains on the ``selection`` slot.
``iteration_settings``      ``{"slot", "step"}``: the slot that holds the link to the iteration's
                            settled settings and the id of the step that gave it, as the gear
                            that settles them sets it. The request's ``epochs`` is their
                            ``epochs`` when the step sets epochs. Unset: a run whose settings
                            step gave the slot of that name is read the same way.
==========================  ======================================================================

and the binding facts ``operations`` (the operations the bound model implements) and
``supports_epochs``.

The step adds the train Job and nothing else: joining the mined selections and listing their
samples in the engine's ``trained`` are the work of the gear that mines.
"""

from collections.abc import Mapping
from typing import Any

from khai.core.cv.api import SCHEMA_VERSION
from khai.core.cv.api import fail
from khai.core.cv.api import decided
from khai.core.cv.api import ErrorCode
from khai.core.cv.api import CapabilityError

from khai_pytorch.gear.decisions.layout.shape import (
    Members,
    Step,
    input_schema,
    laid_out,
    output_schema,
    step_of,
    whole_result,
)
from khai_pytorch.gear.names import TRAIN

COMPONENT = "model.train.layout"
SELECTION = "selection"  # option ``data``'s value for mined samples, and the slot read without a source
SETTINGS = "iteration_settings"  # gear state (where the settled settings are), and their slot
CANDIDATE = "candidate"  # the slot the step gives
SOURCE = "selection_source"  # gear state: where the mined selection to train on is
_NAME = {"type": "string", "minLength": 1}
_BINDING = {
    "type": "object",
    "description": "The model binding: its id, the operations it implements and whether it takes "
    "per-experiment epochs.",
    "required": ["model", "operations", "supports_epochs"],
    "properties": {
        "model": _NAME,
        "operations": {"type": "array", "items": {"type": "string"}},
        "supports_epochs": {"type": "boolean"},
    },
}
_SOURCE = {
    "type": ["object", "null"],
    "description": "Where the mined selection to train on is: the slot that holds it and the step "
    "that gave it (the layout reads the slot only).",
    "required": ["slot"],
    "properties": {"slot": _NAME, "step": _NAME},
}
_SETTLED = {
    "type": ["object", "null"],
    "description": "Where the iteration's settled settings are: the slot that holds the link to "
    "them and the step that gave it (the layout reads the slot only).",
    "required": ["slot"],
    "properties": {"slot": _NAME, "step": _NAME},
}
INPUT = input_schema(
    Members({"data": _NAME}, {"epochs": {"type": ["integer", "null"]}}),
    Members(
        {"binding": _BINDING},
        {
            "slots": {"type": "object", "description": "Slot -> the reference it holds."},
            SOURCE: _SOURCE,
            SETTINGS: _SETTLED,
        },
    ),
)
OUTPUT = output_schema({})


def _check_model(step: Step) -> None:
    """The bound model trains as configured: it has ``train``, and takes per-experiment epochs
    when the step sets them.
    """
    binding, model = step.state["binding"], step.state["binding"]["model"]
    if TRAIN not in binding["operations"]:
        fail(ErrorCode.INVALID_WORKFLOW, f"Model {model} does not implement train", kind=CapabilityError)
    if step.options.get("epochs") is not None and not binding["supports_epochs"]:
        fail(
            ErrorCode.INVALID_SETTINGS,
            f"Model {model} does not support per-experiment epochs; configure them in its binding",
        )


def _settled(step: Step) -> dict[str, Any] | None:
    """The reference to the iteration's settled settings: the slot the gear state of that name
    points at, else the slot of that name; ``None`` when no step settled any. The slot's link
    must be a step's whole result.
    """
    pointer = step.state.get(SETTINGS)
    slot = pointer["slot"] if pointer else SETTINGS
    link = (step.state.get("slots") or {}).get(slot)
    if link and not whole_result(link):
        fail(
            ErrorCode.INVALID_WORKFLOW,
            f"Step {step.id}: slot {slot} must link a step's whole result to read its epochs",
        )
    return {"$slot": slot} if pointer or link else None


def _epochs(step: Step) -> dict[str, Any]:
    """The request's ``epochs``: none when the step sets none; the iteration's settled ones when
    a step settled them; else the option.
    """
    if step.options.get("epochs") is None:
        return {}
    settled = _settled(step)
    return {"epochs": {**settled, "path": ["epochs"]} if settled else {"$option": "epochs"}}


def _request(step: Step) -> dict[str, Any]:
    """The train request without its data source (a ``tuning`` or ``overrides`` left unset leaves
    its field out)."""
    return {
        "schema_version": SCHEMA_VERSION,
        "checkpoint": {"$slot": {"$option": "of"}},
        "validation": {"$dataset": {"$option": "validate_on"}},
        **_epochs(step),
        "hyperparameters": {"$slot": {"$option": "tuning"}},
        "overrides": {"$option": "overrides"},
    }


def _train(request: Mapping[str, Any]) -> dict[str, Any]:
    """The step's own entry: the bound model's ``train`` on ``request``; the candidate slot reads
    its checkpoint.
    """
    component = {"$operation": TRAIN}
    return {"component": component, "request": dict(request), "give": {CANDIDATE: ["checkpoint"]}}


def _selection_slot(step: Step) -> str:
    """The slot of the mined selection to train on: the one the gear that mines names
    (``selection_source``), else the ``selection`` slot.
    """
    source = step.state.get(SOURCE)
    return source["slot"] if source else SELECTION


def layout_train(request: Mapping[str, Any]) -> dict[str, Any]:
    """One ``train`` step: its ``build`` list (the train Job alone; it sets no gear state).
    ``invalid_workflow`` / ``invalid_settings`` name what the workflow must change.
    """
    step = step_of(request)
    _check_model(step)
    if step.options["data"] == SELECTION:
        source = {"pool": {"$dataset": {"$option": "pool"}}, SELECTION: {"$slot": _selection_slot(step)}}
    else:
        source = {"training": {"$dataset": {"$option": "data"}}}
    return laid_out([_train({**_request(step), **source})], {})


def decide_train(call: Any) -> dict[str, Any]:
    """``model.train.layout`` as a decision (the call's answer and ``ask`` play no part: the rule never
    asks).
    """
    return decided(layout_train(call.input), "the train Job")


__all__ = ["COMPONENT", "INPUT", "OUTPUT", "SOURCE", "decide_train", "layout_train"]
