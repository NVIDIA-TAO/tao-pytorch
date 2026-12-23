# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""The names of the modules this stack's code names, listed nowhere in tao-khai. A module is
declared by the base class of its methods (``ops/methods/<module>/base.py``) and described under
``capabilities.methods`` as ``<module>.<method>``; ``measure`` is tao-khai's own base
(``khai.op.methods.measure``).
"""

from khai.core.cv.api import Name


class Module(Name):
    """A module this stack's methods declare, or one it reads a Job's method choice for."""

    NAS = "nas"            # build a candidate student network
    DISTILL = "distill"    # teacher -> student knowledge distillation
    QUANTIZE = "quantize"  # PTQ, mixed precision, QKD
    # The data stack's module: a model's ``score`` Job carries its method choice (hybrid mining's
    # policy), which this stack reads from the Job and never registers a method for.
    MINING = "mining"
