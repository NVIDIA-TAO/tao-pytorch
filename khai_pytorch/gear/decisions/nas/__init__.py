# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""The student search's rules: what to search, how to propose students, how to choose.

The rules decide from numbers; the packs do the heavy work (``nas`` materializes a candidate per
search method, ``distill`` / ``quantize`` / ``compile`` train and build the students, ``measure``
times them on the deployment target). Nothing here imports torch or model code.

* ``space``       the search space a workflow config declares (``catalog`` candidates; ``weight_sharing``
                  and ``agentic`` experimental, not built yet)
* ``strategies``  the NAS controller strategies: ``rule`` (deterministic), ``astra_enhanced`` /
                  ``astra_direct`` (guided through the decision-point handoff, not built yet)
* ``pareto``      the student score: guards first (latency, memory), then the KPI; the Pareto front, the
                  pick (``pareto_pick``) and the answer when nothing fits (``student_shortfall``)
* ``components``  the two decisions (``student.search``, ``student.pareto``) with their schemas
"""
