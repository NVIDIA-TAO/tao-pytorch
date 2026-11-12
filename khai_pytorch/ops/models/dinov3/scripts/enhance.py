# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""DINOv3 as an embedder: CLS embeddings for KHAI's mining (``dinov3.<arch>.<image_size>.cls.v1``).

Usage:
    khai-op embed --model dinov3 --checkpoint model.safetensors --data rows.jsonl --images images/ --output out/
    khai-op mine  --model dinov3 --checkpoint model.safetensors --data proxy.jsonl --images I \\
                  --pool pool.jsonl --pool-images P --output out/ --values values.json
"""
from pathlib import Path
import sys

from khai_data_services.ops.components.data_enhancer import DataEnhancer
from khai_pytorch.ops.scripts import operation_cli

PACK = Path(__file__).resolve().parents[1]


class DINOv3DataEnhancer(DataEnhancer):
    """DINOv3 CLS embeddings (the inferencer's predictions) for KHAI's mining."""

    embedding_name = "cls"

    def embedding_space(self):
        """``dinov3.<arch>.<image_size>.cls.v1``: the CLS space of this architecture and input size."""
        return f"dinov3.{self.config['model']['arch']}.{self.config['image_size']}.cls.v1"

    def embed_one(self, row, image_root):
        """One row's CLS embedding: the inferencer's prediction."""
        return self.pack.predict(row, image_root)["embedding"]


def main(argv=None):
    """Command line for ``embed`` or ``mine`` (named first; KHAI's shared flow); prints the result."""
    argv = sys.argv[1:] if argv is None else list(argv)
    if not argv or argv[0] not in {"embed", "mine"}:
        raise SystemExit("usage: enhance.py {embed|mine} [options]")
    operation_cli(PACK, argv[0], argv[1:])


if __name__ == "__main__":
    main()
