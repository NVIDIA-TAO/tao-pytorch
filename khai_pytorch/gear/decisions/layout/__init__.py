# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""The layout decisions: the steps a ``build`` template cannot lay out. A step type names one
under ``layout:`` in ``steps.yaml``; the engine sends the step's id, its options and the plan
state (``shape``) and gets the step's ``build`` list back, with the gear state the step sets.

* ``train``     the base ``train`` step (part of no gear; any gear's workflow uses it)
* ``students``  the student search's steps: ``search_student``, ``student_eval`` (declared by
                the gear's deploy image) and ``keep_pareto``
* ``quantize``  the ``quantize`` step: calibration only for the precisions that calibrate

``LAYOUTS`` is what the plug-in registers beside the gear's other decisions: component name -> the
JSON Schemas of its input and of its decision, and the rule. A layout answers no decision point
and never asks.
"""

from khai_pytorch.gear.decisions.layout import quantize, students, train

LAYOUTS = {
    train.COMPONENT: {
        "point": None,
        "input_schema": train.INPUT,
        "output_schema": train.OUTPUT,
        "decide": train.decide_train,
    },
    students.SEARCH_LAYOUT: {
        "point": None,
        "input_schema": students.SEARCH_INPUT,
        "output_schema": students.OUTPUT,
        "decide": students.decide_search_student,
    },
    students.EVAL_LAYOUT: {
        "point": None,
        "input_schema": students.EVAL_INPUT,
        "output_schema": students.OUTPUT,
        "decide": students.decide_student_eval,
    },
    students.PARETO_LAYOUT: {
        "point": None,
        "input_schema": students.PARETO_INPUT,
        "output_schema": students.OUTPUT,
        "decide": students.decide_keep_pareto,
    },
    quantize.COMPONENT: {
        "point": None,
        "input_schema": quantize.INPUT,
        "output_schema": quantize.OUTPUT,
        "decide": quantize.decide_quantize,
    },
}

__all__ = ["LAYOUTS"]
