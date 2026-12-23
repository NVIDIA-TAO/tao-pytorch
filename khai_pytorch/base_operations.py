# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""The bound operation declarations this model image publishes to the host."""

from khai.core.cv.api import Ref
from khai.core.cv.api import MiningScoreRequest
from khai.core.cv.api import json_schema

from khai_pytorch.contracts import BASE_CONTRACTS

_REF = json_schema(Ref)
SCORE_REQUEST_SCHEMA = json_schema(MiningScoreRequest)
SCORE_RESULT_SCHEMA = {
    "type": "object",
    "required": ["schema_version", "scores"],
    "additionalProperties": False,
    "properties": {
        "schema_version": {"type": "integer", "minimum": 1},
        "scores": {
            "type": "object",
            "required": ["document", "candidates", "queries"],
            "additionalProperties": False,
            "properties": {"document": _REF, "candidates": _REF, "queries": _REF},
        },
    },
}
EMBED_REQUEST_SCHEMA = {
    "type": "object",
    "required": ["schema_version", "checkpoint", "dataset"],
    "additionalProperties": False,
    "properties": {
        "schema_version": {"type": "integer", "minimum": 1}, "checkpoint": _REF, "dataset": _REF,
        "options": {"type": "object"},
    },
}
EMBED_RESULT_SCHEMA = {
    "type": "object",
    "required": ["schema_version", "embeddings", "sample_ids", "embedding_space", "count"],
    "additionalProperties": False,
    "properties": {
        "schema_version": {"type": "integer", "minimum": 1},
        "embeddings": _REF, "sample_ids": _REF, "embeddings_metadata": _REF,
        "embedding_space": {"type": "string", "minLength": 1}, "count": {"type": "integer", "minimum": 0},
    },
}
KINDS = {
    "predict": "inferencer", "infer": "inferencer", "embed": "inferencer",
    "evaluate": "evaluator", "train": "trainer", "export": "exporter", "score": "enhancer",
}


def bound_components() -> dict:
    """One binding declaration per operation, with the contracts the host previously registered."""
    schemas = {operation: tuple(json_schema(cls) for cls in pair) for operation, pair in BASE_CONTRACTS.items()}
    schemas.update({
        "embed": (EMBED_REQUEST_SCHEMA, EMBED_RESULT_SCHEMA),
        "score": (SCORE_REQUEST_SCHEMA, SCORE_RESULT_SCHEMA),
    })
    return {
        f"model.{operation}": {
            "operation": operation,
            "bound": "binding",
            "kind": kind,
            # score reads the site's mining method choice (``options.methods.mining``), selected for
            # the data stack's ``select``/``mine``; the other operations read no method.
            "uses": {"methods": ["mining"] if operation == "score" else [],
                     "values": ["scoring"] if operation in ("predict", "evaluate") else []},
            "summary": f"{operation.capitalize()} using the bound {{model}} pack.",
            "request": schemas[operation][0],
            "result": schemas[operation][1],
        }
        for operation, kind in KINDS.items()
    }
