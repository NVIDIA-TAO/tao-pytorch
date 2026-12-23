# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Embedder: this model's feature vector of one row, for KHAI's mining.

    python -m khai.core.cv values > values.json   # the decision values a host resolves (the embedding space, ...)
    khai-op embed --pack <this folder> --checkpoint model.pth --data rows.jsonl --images I --output out/ --values values.json

Until ``embed_one`` is implemented (and "embed" is added to the manifest), mining uses the rows' precomputed
embeddings.
"""
from pathlib import Path

from khai_pytorch.ops.components.embedder import Embedder
from khai_pytorch.ops.scripts import operation_cli

PACK = Path(__file__).resolve().parents[1]


class TemplateEmbedder(Embedder):
    """This model's own embedding space (``features``); embedding needs ``embed_one``."""

    embedding_name = "features"

    # TODO: implement embed_one(row, image_root), this model's feature vector of one row, to mine in its own space.


def main(argv=None):
    """Command line for ``embed`` (KHAI's shared flow); prints the result."""
    operation_cli(PACK, "embed", argv)


if __name__ == "__main__":
    main()
