# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""DINOv3 fine-tuning for retrieval: the task's shared supervised contrastive objective
(``tasks.embedding.retrieval.training``) on the CLS embedding; the last ``train.trainable_blocks`` ViT blocks and the
final norm train.

    khai-op train --model dinov3 --checkpoint model.safetensors --data rows.jsonl --images images/ --output out/ --config config.json

The checkpoint holds the timm-layout state dict (``state_dict``), so it loads like the release.
"""
from pathlib import Path

import torch

from khai_pytorch.ops.objectives.embedding_retrieval import (
    RetrievalTrainer,
    last_blocks,
)
from khai_pytorch.ops.scripts import operation_cli

PACK = Path(__file__).resolve().parents[1]


class DINOv3Trainer(RetrievalTrainer):
    """The shared retrieval fine-tuning on the CLS embedding; the last ViT blocks and the final norm train."""

    def trainable_modules(self, count):
        """The last ``count`` ViT blocks and the final norm."""
        inner = self.model.inner
        return [*last_blocks(inner.blocks, count), inner.norm]

    def embed(self, views):
        """The CLS embeddings of a batch of views, in the weights' dtype."""
        return self.model(views.to(self.pack.device, next(self.model.parameters()).dtype))

    def save_checkpoint(self, path):
        """Write the timm-layout state dict, the model id and the ``model`` configuration to ``path``."""
        torch.save({"state_dict": self.model.inner.state_dict(), "khai_model": "dinov3", "model_config": self.config["model"]},
                   path)


def main(argv=None):
    """Command line for ``train`` (KHAI's shared flow); prints the result."""
    operation_cli(PACK, "train", argv)


if __name__ == "__main__":
    main()
