# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""The model gear's own names: tao-khai lists none of them. They reach the host as text in this
gear's declarations (``gear.yaml``, ``steps.yaml``, ``components.yaml``) and in what its decisions
return.
"""

from khai.core.cv.api import Name, SearchMethod


class FitAction(Name):
    """The next rung of the fit ladder (decision point ``next_fit_action``): cheapest first."""

    FP16 = "fp16"
    INT8 = "int8"
    MIXED_PRECISION = "mixed_precision"
    QKD = "qkd"
    STUDENT = "student"  # search a student (INT8 still misses latency or memory)
    STOP = "stop"


# The fit ladder's rungs that produce a quantized model (``fit`` option ``actions``).
FIT_RUNGS = (FitAction.FP16, FitAction.INT8, FitAction.MIXED_PRECISION, FitAction.QKD)


class Strategy(Name):
    """How the NAS controller proposes students (the ablation axis): ``rule`` searches the declared space
    alone; with ``astra_enhanced`` Astra narrows the space and the rule searches it; with ``astra_direct``
    Astra proposes the students.
    """

    RULE = "rule"
    ASTRA_ENHANCED = "astra_enhanced"
    ASTRA_DIRECT = "astra_direct"


# Search methods a search space may use only with ``experimental: true``
EXPERIMENTAL_SEARCH = frozenset({SearchMethod.WEIGHT_SHARING, SearchMethod.AGENTIC})

STUDENT_ID_PREFIX = "s"  # the prefix of a student's id (``<prefix>_<readable spec>``)

class StopCause(Name):
    """What a step of this gear ends a run with (a ``stop_if`` item's ``cause``); ``gear.yaml``
    ``stops`` gives each one's contract reason.
    """

    PARETO_CONVERGED = "pareto_converged"          # the student search stopped improving
    ACCURACY_DROP_EXCEEDED = "accuracy_drop_exceeded"  # no fit rung kept the accuracy within max_drop
    # stopped by ``check_deployment``, a step type of the gear's second image (the deploy image)
    DEPLOYMENT_MET = "deployment_met"              # the teacher already meets the deployment guards


STOP_CAUSES = StopCause.values()

TRAIN = "train"  # the stack's train operation (``khai_pytorch.ops.names``); decisions cannot import ops
