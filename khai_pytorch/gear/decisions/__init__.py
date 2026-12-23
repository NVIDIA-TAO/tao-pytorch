# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Model-gear decisions, as pure rules (JSON in, JSON out): the fit ladder for the compressed
teacher and the student (``ladder``) and the student search (``nas``).

``DECISIONS`` is what the model plug-in registers (``ops/plugin.py``): component name -> its
decision point (``None`` for a rule that never asks), the JSON Schemas of its input and of its
decision, and the rule. A rule takes the call (``input``, the submitted ``answer`` or ``None``,
``ask``) and returns ``{"decision", "reason"}`` or, when it asks, ``{"pending": {...}}``
(``khai.core.cv.schema.decisions``). The rules import ``khai.core`` and this package only.

The layout decisions (``layout``) are registered beside them: the steps a ``build`` template cannot
lay out (``train``, ``search_student``, ``student_eval``, ``keep_pareto``, ``quantize``) each
return their ``build`` list. They answer no decision point.

So is the stage result (``result``): the component a workflow names under ``result:``, which
gives the gear's parts of a stage result once the workflow's run has ended.
"""

from khai_pytorch.gear.decisions import ladder, result
from khai_pytorch.gear.decisions.layout import LAYOUTS
from khai_pytorch.gear.decisions.nas import components as nas

DECISIONS = {
    ladder.NEXT_ACTION_COMPONENT: {
        "point": ladder.NEXT_ACTION_POINT,
        "input_schema": ladder.NEXT_ACTION_INPUT,
        "output_schema": ladder.ADVICE_SCHEMA,
        "decide": ladder.decide_next_action,
    },
    ladder.PRECISION_COMPONENT: {
        "point": ladder.PRECISION_POINT,
        "input_schema": ladder.PRECISION_INPUT,
        "output_schema": ladder.ADVICE_SCHEMA,
        "decide": ladder.decide_student_precision,
    },
    nas.SEARCH_COMPONENT: {
        "point": None,  # the search answers search_space and students by rule; it never asks
        "input_schema": nas.SEARCH_INPUT,
        "output_schema": nas.search_output_schema(),
        "decide": nas.decide_search,
    },
    nas.PARETO_COMPONENT: {
        "point": None,  # the pick answers pareto_pick and student_shortfall by rule; it never asks
        "input_schema": nas.PARETO_INPUT,
        "output_schema": nas.pareto_output_schema(),
        "decide": nas.decide_pareto,
    },
    result.COMPONENT: {
        "point": None,  # the stage result is read from the run by rule; it never asks
        "input_schema": result.INPUT,
        "output_schema": result.OUTPUT,
        "decide": result.decide_result,
    },
    **LAYOUTS,
}

__all__ = ["DECISIONS"]
