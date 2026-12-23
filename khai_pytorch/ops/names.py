# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""The model stack's operations, as the wire and the manifests' ``operations`` name them; tao-khai's
``khai.core.cv.vocab.Operation`` lists only the engine's own Jobs, and the deploy and data stacks
name their own.
"""

from khai.core.cv.api import Name


class StackOperation(Name):
    """An operation this stack runs."""

    PREDICT = "predict"      # measurements on a dataset (the analyze step reads them)
    EVALUATE = "evaluate"    # measurements + the task's metrics
    TRAIN = "train"          # train or fine-tune the bound model
    INFER = "infer"          # predictions on an unlabeled pool
    EXPORT = "export"        # ONNX export of the bound model
    EMBED = "embed"          # unit-vector embeddings, one per dataset row
    SCORE = "score"          # mining scores for hybrid mining's select
    DISTILL = "distill"      # teacher -> student knowledge distillation
    QUANTIZE = "quantize"    # PTQ / mixed precision / QKD of a checkpoint
    MEASURE = "measure"      # the timing measure tao-khai's base method shares with deploy
    MINE = "mine"            # a hybrid mining round's proxy Job (the data stack's step runs it)



# The operations a pack must implement (a frozen encoder without ``train`` still joins evaluation
# workflows); which others a model implements its manifest says (``operations``).
REQUIRED_PACK_OPERATIONS = (StackOperation.PREDICT, StackOperation.EVALUATE)

# Every operation this stack runs (``PLUGIN.operations`` minus the engine's ``decide``); ``mine``
# is a Job the data stack's step runs, not an operation of this stack.
OPERATIONS = frozenset(member for member in StackOperation if member is not StackOperation.MINE)

# The capabilities this stack offers a bound model, published in the image's
# ``capabilities.provides``: a ``{capability: name, of: bound_model}`` build entry resolves to
# ``<operation>.<model>``; ``request``/``gives`` are the kind ids of the documents exchanged.
PROVIDES = {
    "embed": {
        "operation": StackOperation.EMBED,
        "bound": "model",
        "request": "khai/embed-request@1",
        "gives": "khai/embeddings@1",
    },
    "score": {
        "operation": StackOperation.SCORE,
        "bound": "model",
        "request": "khai/mining-score-request@1",
        "gives": "khai/mining-scores@1",
    },
}
