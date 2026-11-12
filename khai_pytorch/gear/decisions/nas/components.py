# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""The model gear's two decisions, as components: propose students (``student.search``) and keep the
Pareto pick (``student.pareto``).

The runner owns these decisions; their request and result contracts are khai's
(``khai.core.cv.schema.KINDS``). Every component that touches a model or the device
(``student.check-deployment``, ``.distill``, ``.evaluate``, ``.quantize``, ``.compile``) runs as a Job
(``runner.compose.JOB_COMPONENTS``); khai.op's ``core/runtime/model_gear.py`` does the work and
dispatches the packs' ops.

Each decision is registered with a fixed description (``DECISIONS``), which the component's binding
digest covers.
"""

from khai.core.cv.schema import ComponentDescriptor
from khai.core.cv.vocab import COMPONENT_VERSION, ComponentId, ComponentKind

from khai.harness.cv.documents import SCHEMA_VERSION
from khai_pytorch.gear.decisions.nas.pareto import (
    choose,
    pareto_front,
    scored,
    shortfall,
)
from khai_pytorch.gear.decisions.nas.strategies import propose


def search_students(request):
    """NAS controller step: propose the next students (``rule``: untried catalog candidates; Astra via
    decisions).
    """
    tried = [s["id"] for round_scores in request.get("history", []) for s in round_scores]
    students = propose(request, tried)
    return {"schema_version": SCHEMA_VERSION, "students": students}


def select_pareto(request):
    """Keep the Pareto front over every round so far and the best student; ``improved`` is False once
    the front has not changed for ``patience`` rounds (the stage then stops and its final steps run).
    When the pick breaks a guard, ``shortfall`` carries the coded ``student_shortfall`` answer.
    """
    rounds, kpi = [*request.get("history", []), request["scores"]], request["kpi"]
    fronts = [pareto_front([s for r in rounds[: i + 1] for s in r], kpi) for i in range(len(rounds))]
    unchanged = 0
    for before, after in zip(fronts, fronts[1:]):
        unchanged = unchanged + 1 if after == before else 0
    best = choose([s for r in rounds for s in r], kpi)
    holds = bool(best and scored(best, kpi)["guards_hold"])
    answer = shortfall({"guards_hold": holds})
    return {
        "schema_version": SCHEMA_VERSION,
        "front": fronts[-1],
        "chosen": best["id"] if best else None,
        "student": (best or {}).get("checkpoint"),
        "guards_hold": holds,
        "improved": unchanged < request["patience"],
        **({"shortfall": answer} if answer else {}),
    }


# component -> (its kind, the function, its registered description)
DECISIONS = {
    ComponentId.STUDENT_SEARCHER: (
        ComponentKind.STUDENT_SEARCHER,
        search_students,
        "Propose the next students (NAS controller step)",
    ),
    ComponentId.PARETO_SELECTOR: (
        ComponentKind.PARETO_SELECTOR,
        select_pareto,
        "Keep the Pareto front over every round and the best student",
    ),
}


def register_model_gear(registry):
    """Register the model gear's decisions (the pack-backed components are Jobs registered by
    ``runner.compose.default_registry``).
    """
    for component, (kind, function, description) in DECISIONS.items():
        registry.register_function(
            ComponentDescriptor(
                id=component, version=COMPONENT_VERSION, kind=kind, description=description
            ),
            function,
        )
