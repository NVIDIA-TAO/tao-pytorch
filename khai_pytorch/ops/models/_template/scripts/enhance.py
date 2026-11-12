# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""DataEnhancer: embed, mine and pseudo-label.

    python -m khai.core.cv values > values.json   # the decision values a host resolves (mining params, confidence, ...)
    khai-op mine --pack <this folder> --checkpoint model.pth --data proxy.jsonl --images I --pool pool.jsonl --pool-images P \
                 --output out/ --embedding-space <name of the rows' precomputed embeddings> --values values.json
    khai-op pseudo_label --pack <this folder> --checkpoint model.pth --data rows.jsonl --images I --output out/ --values values.json

Until ``embed_one`` is implemented (and "embed" is added to the manifest), mining
uses the rows' precomputed embeddings named by ``--embedding-space``.
"""
from pathlib import Path
import sys

from khai_data_services.ops.components.data_enhancer import DataEnhancer
from khai_pytorch.ops.scripts import operation_cli

PACK = Path(__file__).resolve().parents[1]


class TemplateDataEnhancer(DataEnhancer):
    """The base mining and pseudo-labelling; mining in this model's own space (``features``) needs ``embed_one``."""

    embedding_name = "features"

    # TODO: implement embed_one(row, image_root), this model's feature vector of one row, to mine in its own space.

    def accept(self, row, prediction):
        """Keep every pseudo label (the default); add confidence checks here."""
        return True  # TODO (optional): keep only confident pseudo labels.


def main(argv=None):
    """Command line for ``embed``, ``mine`` or ``pseudo_label`` (named first; KHAI's shared flow); prints the result."""
    argv = sys.argv[1:] if argv is None else list(argv)
    if not argv or argv[0] not in {"embed", "mine", "pseudo_label"}:
        raise SystemExit("usage: enhance.py {embed|mine|pseudo_label} [options]")
    operation_cli(PACK, argv[0], argv[1:])


if __name__ == "__main__":
    main()
