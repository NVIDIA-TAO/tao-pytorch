# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""synthetic: new training rows for the failures a DEFT round generates for (``vocab.Module.SYNTHETIC``, run by the
``generate`` operation's ``generate.synthetic`` component).

Methods (one file each, registered by name):

* ``zimage_t2i_v2``  PAS pedestrians from a text-to-image endpoint, kept when the PAS verifier confirms them: the
  ``pas-sdg`` skill's run, for the causes the round's router chose (``pas_quota_plan`` makes its quota plan).
"""
from khai_pytorch.ops.methods.synthetic.zimage_t2i_v2 import ZImageT2IV2

__all__ = ["ZImageT2IV2"]
