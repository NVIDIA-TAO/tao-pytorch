# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""nas: (base model, candidate spec from the NAS controller) → candidate student network.

Methods (one file each, registered by name; one per ``vocab.SearchMethod``):

* ``catalog_variant``  catalog: a pretrained catalog model or a smaller member of the teacher's family.  (skeleton)
* ``weight_sharing``   weight_sharing: pruned / supernet subnets from the teacher's weights.  (skeleton, experimental)
* ``agentic_edit``     agentic: an Astra-proposed typed architecture edit.  (skeleton, experimental)
"""
from khai_pytorch.ops.methods.nas.agentic_edit import AgenticEdit
from khai_pytorch.ops.methods.nas.base import NasMethod
from khai_pytorch.ops.methods.nas.catalog_variant import CatalogVariant
from khai_pytorch.ops.methods.nas.weight_sharing import WeightSharing

__all__ = ["AgenticEdit", "CatalogVariant", "NasMethod", "WeightSharing"]
