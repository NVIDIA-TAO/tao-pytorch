# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""The quota plan of a PAS synthetic-data run (skill ``pas-sdg``), made from the causes a DEFT round generates for.

The round's failure router (khai's ``route.failures``) chooses the causes from the gap analysis' root-cause ledger;
the ``pas-sdg`` run takes a quota plan (``skills/pas-sdg/references/quota_plan.schema.json``): per weak attribute
value, a slot (``A``, ``A+``, ``B``, ``C``, ``D``) and the number of images to make. This module is the step between
them. It decides nothing about what to generate: the causes are the router's, the numbers are the Job's (``milestone``,
``count``), and ``exclude`` names targets the Job cannot make now.

The slot rules are the ones the run's own validator (``skills/pas-sdg/scripts/run_skill.py``) enforces; a cause the
planner cannot make is listed in ``unsupported`` with the reason, never dropped silently or guessed into another value.
"""
from collections.abc import Collection, Mapping, Sequence
from typing import Any

PLAN_SCHEMA_VERSION = "1.0"
SHOE_COLORS = ("grey", "beige", "white", "brown", "green", "black")
ACCESSORY_KINDS = ("bag", "backpack", "glasses", "hat")
SLOT_ATTRIBUTES = {"top outer type": "A", "bottom type": "A", "top outer color": "A+", "bottom color": "B",
                   "shoe color": "C", "shoe type": "C", "accessory": "D"}


def unsupported_reason(attribute: str, value: str, top_types: Collection[str]) -> str | None:
    """Why the planner cannot make ``attribute=value``, or None when it can."""
    if attribute not in SLOT_ATTRIBUTES:
        return f"the planner does not make the attribute {attribute!r}"
    ok = {"top outer type": value != "dress" and value in top_types,
          "bottom type": value == "dress",
          "top outer color": value == "beige",
          "bottom color": value in ("grey", "beige"),
          "shoe type": value == "sandals",
          "shoe color": value in SHOE_COLORS,
          "accessory": _accessory_ok(value)}[attribute]
    return None if ok else f"the planner cannot make {attribute} = {value!r}"


def _accessory_ok(value: str) -> bool:
    """``<color> bag`` or ``<color> backpack``, or ``black glasses`` or ``black hat``."""
    parts = value.split(" ", 1)
    return len(parts) == 2 and parts[1] in ACCESSORY_KINDS and (parts[1] in ("bag", "backpack") or parts[0] == "black")


def check_params(milestone: Any, count: Any) -> None:
    """Raise ``ValueError`` unless ``milestone`` and ``count`` are positive integers and ``count`` <= ``milestone``."""
    for name, value in (("milestone", milestone), ("count", count)):
        if isinstance(value, bool) or not isinstance(value, int) or value < 1:
            raise ValueError(f"{name} must be a positive integer, got {value!r}")
    if count > milestone:
        raise ValueError(f"count ({count}) is above the milestone ({milestone}): "
                         "a target cannot need more images than the run makes")


def quota_plan_of(causes: Sequence[Mapping[str, Any]], *, name: str, milestone: int, count: int,
                  top_types: Collection[str], exclude: Collection[str] = ()) -> dict[str, Any]:
    """The quota plan for ``causes`` (the round's routing choice: ``[{"cause": "RC-nn", "name": "attribute=value"}]``).

    Returns ``{"quota_plan": plan or None, "targets": [{"cause", "name", "slot"}], "unsupported": [{"cause", "name",
    "reason"}], "excluded": [{"cause", "name"}]}``. ``quota_plan`` (named ``name``) is None when no cause can be made.
    Every target asks for ``count`` images in a run of ``milestone`` accepted images; ``top_types`` are the top outer
    types the planner knows (the ``natural_dist`` of the domain config). Raises ``ValueError`` for bad numbers, or when
    the A+ beige and dress quotas together exceed the images of the run (the run would refuse it).
    """
    check_params(milestone, count)
    skipped = set(exclude)
    targets, unsupported, excluded, plan_targets, seen = [], [], [], [], set()
    for cause in causes:
        if cause["name"] in seen:
            continue
        seen.add(cause["name"])
        attribute, _, value = cause["name"].partition("=")
        reason = unsupported_reason(attribute, value, top_types)
        if reason:
            unsupported.append({"cause": cause["cause"], "name": cause["name"], "reason": reason})
        elif value in skipped or cause["name"] in skipped:
            excluded.append({"cause": cause["cause"], "name": cause["name"]})
        else:
            slot = SLOT_ATTRIBUTES[attribute]
            targets.append({"cause": cause["cause"], "name": cause["name"], "slot": slot})
            plan_targets.append({"weak_attribute": attribute, "target": value, "slot": slot, "count": count,
                                 "note": f"{cause['cause']}: {cause['name']}"})
    made = {(t["slot"], t["target"]) for t in plan_targets}
    if {("A+", "beige"), ("A", "dress")} <= made and 2 * count > milestone:
        raise ValueError("the A+ beige and dress quotas exceed the images of the run")
    plan = {"schema_version": PLAN_SCHEMA_VERSION, "name": name,
            "description": "Targets the round's router generates for, from the root-cause ledger.",
            "milestone": milestone, "targets": plan_targets} if plan_targets else None
    return {"quota_plan": plan, "targets": targets, "unsupported": unsupported, "excluded": excluded}
