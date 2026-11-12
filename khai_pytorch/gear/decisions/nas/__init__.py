# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""The model-architecture gear's controller: what to search, how to propose students, how to choose.

The runner decides from numbers here; the packs do the heavy work (``khai/op/model_gear``: ``nas``
materializes a candidate per search method, ``distill`` / ``quantize`` / ``compile`` train and build the
students, ``measure`` times them on the deployment target). Nothing here imports torch or model code.

* ``space``       the search space a workflow config declares (``catalog`` candidates; ``weight_sharing``
                  and ``agentic`` experimental, not built yet)
* ``strategies``  the NAS controller strategies: ``rule`` (deterministic), ``astra_enhanced`` /
                  ``astra_direct`` (AITL guidance through the decision-point handoff); the ablation axis
* ``pareto``      the student score: guards first (latency, memory), then the KPI; the Pareto front, the
                  pick (``pareto_pick``) and the answer when nothing fits (``student_shortfall``)
* ``components``  the two decisions as components (search, Pareto pick); pack-backed ones run as Jobs
                  (``runner/compose``)
* ``report``      the SearchReport (every student tried, the front, the chosen one)
"""

from khai_pytorch.gear.decisions.nas.components import (
    DECISIONS,
    register_model_gear,
)
from khai_pytorch.gear.decisions.nas.pareto import (
    choose,
    pareto_front,
    scored,
    shortfall,
)
from khai_pytorch.gear.decisions.nas.report import Search, search_report
from khai_pytorch.gear.decisions.nas.space import (
    catalog_candidates,
    check_method,
    family_members,
)
from khai_pytorch.gear.decisions.nas.strategies import STRATEGIES, propose

__all__ = [
    "DECISIONS",
    "Search",
    "STRATEGIES",
    "catalog_candidates",
    "check_method",
    "choose",
    "family_members",
    "pareto_front",
    "propose",
    "register_model_gear",
    "scored",
    "search_report",
    "shortfall",
]
