# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Model-gear decisions: the fit ladder for the compressed teacher and the student (``ladder``) and
the NAS controller for students (``nas``).
"""

from khai_pytorch.gear.decisions.ladder import (
    Advice,
    Ladder,
    first_rung,
    recommend,
)
from khai_pytorch.gear.decisions.nas import register_model_gear

__all__ = ["Advice", "Ladder", "first_rung", "recommend", "register_model_gear"]
