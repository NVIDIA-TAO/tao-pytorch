# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""The model stack's ops as commands: ``khai-op <operation> --...``, for a workflow step or a shell that has no Job.

A command does what the operation's Job does, with the same method; what every command shares is ``khai.op.commands``.
The pack scripts (``khai-op train``, ``evaluate``, ``export`` ...) are ``khai_pytorch.ops.scripts``.
"""
from khai.core.cv.vocab import Operation
from khai_pytorch.ops.commands.edit_graph import edit_graph
from khai_pytorch.ops.commands.quantize import quantize

COMMANDS = {Operation.QUANTIZE.value: quantize, Operation.EDIT_GRAPH.value: edit_graph}

__all__ = ["COMMANDS"]
