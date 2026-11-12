# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""SegFormer data enhancement: image embeddings from the MiT encoder for mining.

    khai-op embed --model segformer --checkpoint model.pth --data rows.jsonl --images images/ --output out/ \\
                  --config config.json --values values.json
    khai-op mine  --model segformer --checkpoint model.pth --data proxy.jsonl --images I \\
                  --pool pool.jsonl --pool-images P --output out/ --config config.json --values values.json

The embedding is the global average of the last MiT stage (TAO's ``forward_pre_logits``),
computed with the loaded checkpoint, so it tracks fine-tuning.
"""
from pathlib import Path
import sys

import torch

from khai_data_services.ops.components.data_enhancer import DataEnhancer
from khai_pytorch.ops.scripts import operation_cli

PACK = Path(__file__).resolve().parents[1]


class SegFormerDataEnhancer(DataEnhancer):
    """MiT encoder global-average image embeddings for KHAI's mining."""

    embedding_name = "mit-gap"

    def embedding_space(self):
        """``segformer.<backbone>.mit-gap.v<version>``: the space of this MiT variant."""
        return f"segformer.{self.config['model']['backbone']}.{self.embedding_name}.v{self.embedding_version}"

    def embed_one(self, row, image_root):
        """The image's global-average embedding from the last MiT stage (``forward_pre_logits``)."""
        inputs = self.pack.data.load_sample(row, image_root)
        with torch.inference_mode():
            return self.model.backbone.forward_pre_logits(inputs["image"][None].to(self.pack.device))[0].float().cpu().numpy()


def main(argv=None):
    """Command line for ``embed`` or ``mine`` (named first; KHAI's shared flow); prints the result."""
    argv = sys.argv[1:] if argv is None else list(argv)
    if not argv or argv[0] not in {"embed", "mine"}:
        raise SystemExit("usage: enhance.py {embed|mine} [options]")
    operation_cli(PACK, argv[0], argv[1:])


if __name__ == "__main__":
    main()
