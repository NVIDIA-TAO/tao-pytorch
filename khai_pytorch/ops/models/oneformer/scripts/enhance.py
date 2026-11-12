# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""OneFormer data enhancement: image embeddings from the Swin backbone for mining.

    khai-op embed --model oneformer --checkpoint model.pth --data rows.jsonl --images images/ --output out/ \\
                  --config config.json --values values.json
    khai-op mine  --model oneformer --checkpoint model.pth --data proxy.jsonl --images I \\
                  --pool pool.jsonl --pool-images P --output out/ --config config.json --values values.json

The embedding is the global average of the last Swin stage (``res5``) at the test resolution, computed with the
loaded checkpoint, so it tracks fine-tuning.
"""
from pathlib import Path
import sys

import torch

from khai_data_services.ops.components.data_enhancer import DataEnhancer
from khai_pytorch.ops.scripts import operation_cli

PACK = Path(__file__).resolve().parents[1]


class OneFormerDataEnhancer(DataEnhancer):
    """Swin ``res5`` global-average image embeddings for KHAI's mining."""

    embedding_name = "res5-gap"

    def embedding_space(self):
        """``oneformer.swin-<embed_dim>.res5-gap.v<version>``: the space of this Swin width."""
        swin = self.config["model"]["backbone"]["swin"]
        return f"oneformer.swin-{swin['embed_dim']}.{self.embedding_name}.v{self.embedding_version}"

    def embed_one(self, row, image_root):
        """The mean of the image's ``res5`` features over the cells that are not padding."""
        inputs = self.pack.data.load_sample(row, image_root)
        height, width = inputs["resized_size"]
        with torch.inference_mode():
            features = self.model.backbone(inputs["image"][None].to(self.pack.device))["res5"]
            valid = features[..., : -(-height // 32), : -(-width // 32)]  # Exclude padding cells.
            return valid.mean((-2, -1))[0].float().cpu().numpy()


def main(argv=None):
    """Command line for ``embed`` or ``mine`` (named first; KHAI's shared flow); prints the result."""
    argv = sys.argv[1:] if argv is None else list(argv)
    if not argv or argv[0] not in {"embed", "mine"}:
        raise SystemExit("usage: enhance.py {embed|mine} [options]")
    operation_cli(PACK, argv[0], argv[1:])


if __name__ == "__main__":
    main()
