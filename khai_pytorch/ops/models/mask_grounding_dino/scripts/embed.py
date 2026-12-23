# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Mask Grounding DINO as an embedder: text embeddings of the expressions for KHAI's mining.

    khai-op embed --model mask-grounding-dino --checkpoint C --data rows.jsonl --images I --output out/ \\
                  --values values.json

Embeddings (``mask-grounding-dino.text.v<version>``) come from the model's own text path: BERT -> ``feat_map``
projection, mean-pooled over real tokens. They track the loaded checkpoint, so queries and pool
are always embedded with the same weights.
"""
from pathlib import Path

import torch

from khai_pytorch.ops.components.embedder import Embedder
from khai_pytorch.ops.scripts import operation_cli
from khai_pytorch.ops.models.mask_grounding_dino.dataloader import caption
from khai_pytorch.ops.models.mask_grounding_dino.model.text.bertwraper import generate_masks_with_special_tokens_and_transfer_map

PACK = Path(__file__).resolve().parents[1]


class MgdEmbedder(Embedder):
    """The model's text embeddings of the expressions, for KHAI's mining."""

    embedding_name = "text"

    def embed_one(self, row, image_root):
        """The expression's text embedding: BERT -> ``feat_map``, mean-pooled over the real tokens."""
        network = self.model.model
        with torch.inference_mode():
            tokenized = network.tokenizer([caption(row)], padding='longest', truncation=True,
                                          max_length=network.max_text_len, return_tensors='pt').to(self.pack.device)
            attention, positions, _ = generate_masks_with_special_tokens_and_transfer_map(
                tokenized, network.specical_tokens, network.tokenizer)
            encoder_inputs = {k: v for k, v in tokenized.items() if k != 'attention_mask'}
            encoder_inputs.update(attention_mask=attention, position_ids=positions)  # As in the model's forward.
            tokens = network.feat_map(network.bert(**encoder_inputs)['last_hidden_state'])[0]
            valid = tokenized['attention_mask'][0].bool()
            return tokens[valid].mean(0).float().cpu().numpy()


def main(argv=None):
    """Command line for ``embed`` (KHAI's shared flow); prints the result."""
    operation_cli(PACK, "embed", argv)


if __name__ == '__main__':
    main()
