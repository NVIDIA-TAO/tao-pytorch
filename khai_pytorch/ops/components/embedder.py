# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Embedder: one vector per sample in the model's own embedding space.

``embed`` is what only the model can do for mining: a model-free ``mine`` reads the vectors the ``embed``
operation saves (``khai.op.embeddings``) and selects from them. A model implements ``embed_one`` (or
``embed_many`` to batch; rows with the same ``embed_key`` are embedded once) and may name
its space (``embedding_name``, ``embedding_space``); the space's version is the Job's
``options.embedding_space``.
"""
from collections.abc import Hashable, Iterable, Iterator, Mapping, Sequence
from pathlib import Path
from typing import Any

import numpy as np
from khai.op.api import Component, UnsupportedOperation
from khai.op.api import EMBEDDING_DTYPE

from khai_pytorch.ops.names import StackOperation

Row = Mapping[str, Any]
EMBED_PHASE = StackOperation.EMBED   # the progress phase of a Job's embedded rows


class Embedder(Component):
    """A pack's embedder; subclasses implement ``embed_one``."""

    embedding_name = None    # a model may name its own space; None: the Job's ``options.embedding_space`` name

    @property
    def embedding_version(self) -> int:
        """The version of this model's own embedding space (the Job's ``options.embedding_space``)."""
        return self.resolved.embedding_space()["version"]

    def embedding_space(self) -> str:
        """The name of this model's own embedding space (``<model>.<name>.v<version>``)."""
        name = self.embedding_name or self.resolved.embedding_space()["name"]
        return f"{self.model_id}.{name}.v{self.embedding_version}"

    def embed_one(self, row: Row, image_root: str | Path) -> Any:
        """One row's embedding vector in this model's own space (a selection normalizes it to unit length)."""
        raise UnsupportedOperation(f"{self.model_id} does not implement Embedder.embed_one")

    def embed_key(self, row: Row) -> Hashable:
        """What a row's vector is computed from: rows with equal keys share one vector. Default: the sample id; a
        model whose vector depends only on the image (or the text) keys rows by it.
        """
        return self.task.sample_id(row)

    def embed_many(self, rows: Sequence[Row], image_root: str | Path) -> Iterator[Any]:
        """The rows' embedding vectors, in row order; ``embed`` passes one row per ``embed_key``, ordered by the
        key's text (keys that start alike, e.g. ``("image", ...)``, come together). Default: ``embed_one`` per row;
        a model overrides it to embed in batches.
        """
        for row in rows:
            yield self.embed_one(row, image_root)

    def embed(self, rows: Iterable[Row], image_root: str | Path) -> dict[str, np.ndarray]:
        """``{sample_id: float32 vector}`` in this model's embedding space, the model's values unchanged: each
        ``embed_key`` is embedded once (each ticks the Job's progress) and its vector given to every row of that
        key. ``ValueError`` for a vector that is not finite, nonempty and nonzero.
        """
        rows = list(rows)
        keys = [self.embed_key(row) for row in rows]
        inputs = {}
        for key, row in zip(keys, rows):
            inputs.setdefault(key, row)
        order = sorted(inputs, key=str)
        vectors = {}
        embedded = self.embed_many([inputs[key] for key in order], image_root)
        for key, vector in zip(self.progress.each(EMBED_PHASE, order), embedded, strict=True):
            vector = np.asarray(vector, dtype=EMBEDDING_DTYPE)
            if vector.ndim != 1 or not vector.size or not np.isfinite(vector).all() or not vector.any():
                raise ValueError("Embeddings must be finite, nonempty, nonzero vectors")
            vectors[key] = vector
        return {self.task.sample_id(row): vectors[key] for row, key in zip(rows, keys)}
