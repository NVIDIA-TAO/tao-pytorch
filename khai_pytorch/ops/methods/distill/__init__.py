# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""distill: (teacher, student, data, mode short | full) → student checkpoint.

Methods (one file each, registered by name):

* ``logit_kd``  Match the teacher's output distribution (temperature-scaled KL) plus the task loss.  (skeleton)

Planned, add one file each when needed:

* ``feature_kd`` (intermediate features, needs feature taps)
* ``task_kd`` (task-specific KD, e.g. detection boxes)
"""
from khai_pytorch.ops.methods.distill.base import DistillMethod
from khai_pytorch.ops.methods.distill.logit_kd import LogitKD

__all__ = ["DistillMethod", "LogitKD"]
