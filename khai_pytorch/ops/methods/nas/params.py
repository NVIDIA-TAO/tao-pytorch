# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""``nas`` method params: how a candidate student network is built, one method per search method
(``vocab.SearchMethod``). Shapes only; values: the method's declared ``defaults``.
None takes params yet.
"""

from khai.core.cv.api import Document


class CatalogVariant(Document):
    """Load a pretrained catalog variant (the candidate comes from the NAS controller)."""


class WeightSharing(Document):
    """Derive a subnet from the teacher's weights by pruning or supernet sampling (experimental)."""


class AgenticEdit(Document):
    """Apply an Astra-proposed typed architecture edit; validity, export and latency are checked before
    training (experimental).
    """
