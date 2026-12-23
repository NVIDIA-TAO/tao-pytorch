# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""``distill`` method params: teacher-to-student knowledge distillation (shapes only; values: the method's
declared ``defaults``).
"""

from khai.core.cv.api import Document, Fraction, PositiveFloat


class LogitKD(Document):
    """Temperature-scaled KL to the teacher's outputs plus the task loss."""

    temperature: PositiveFloat  # softmax temperature
    kd_weight: Fraction  # weight of the KD term; 0 = ground-truth-only diagnostic run
