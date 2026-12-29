# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""edit_graph: (export, script) → the export with its ONNX graphs changed, e.g. a block replaced by a plugin node.

Methods (one file each, registered by name):

* ``python``  A Python script with a ``rewrite(model, **arguments)`` function.
"""
from khai_pytorch.ops.methods.edit_graph.base import EditGraphMethod
from khai_pytorch.ops.methods.edit_graph.python import Python

__all__ = ["EditGraphMethod", "Python"]
