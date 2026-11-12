# Ported for KHAI from NVIDIA TAO PyTorch (nvidia_tao_pytorch/cv/oneformer/model/transformer_decoder/text_transformer.py), Apache-2.0.
# Changes: relative imports; the context-decoder blocks OneFormer does not use are removed.
# SPDX-FileCopyrightText: Copyright (c) 2025 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""CLIP-style text encoder for OneFormer's contrastive loss (``TextTransformer``)."""

import torch
import torch.utils.checkpoint as checkpoint
from torch import nn
from collections import OrderedDict


class QuickGELU(nn.Module):
    """CLIP's fast GELU approximation."""

    def forward(self, x: torch.Tensor):
        """``x * sigmoid(1.702 * x)``, elementwise."""
        return x * torch.sigmoid(1.702 * x)


class ResidualAttentionBlock(nn.Module):
    """CLIP's pre-norm block: self-attention under the additive ``attn_mask`` and a QuickGELU MLP, each added back;
    sequence-first (L, N, D) tensors.
    """

    def __init__(self, d_model: int, n_head: int, attn_mask: torch.Tensor = None):
        super().__init__()

        self.attn = nn.MultiheadAttention(d_model, n_head)
        self.ln_1 = nn.LayerNorm(d_model)
        self.mlp = nn.Sequential(
            OrderedDict(
                [
                    ("c_fc", nn.Linear(d_model, d_model * 4)),
                    ("gelu", QuickGELU()),
                    ("c_proj", nn.Linear(d_model * 4, d_model)),
                ]
            )
        )
        self.ln_2 = nn.LayerNorm(d_model)
        self.attn_mask = attn_mask

    def attention(self, x: torch.Tensor, key_padding_mask: torch.Tensor):
        """Self-attention of ``x`` (L, N, D) under ``attn_mask`` (moved to ``x``'s dtype and device) and
        ``key_padding_mask``.
        """
        self.attn_mask = (
            self.attn_mask.to(dtype=x.dtype, device=x.device)
            if self.attn_mask is not None
            else None
        )
        return self.attn(
            x,
            x,
            x,
            need_weights=False,
            attn_mask=self.attn_mask,
            key_padding_mask=key_padding_mask,
        )[0]

    def forward(self, x: torch.Tensor, key_padding_mask=None):
        """``x`` (L, N, D) -> (L, N, D): attention, then MLP, each on the LayerNorm of its input and added back."""
        x = x + self.attention(self.ln_1(x), key_padding_mask=key_padding_mask)
        x = x + self.mlp(self.ln_2(x))
        return x


class Transformer(nn.Module):
    """CLIP's transformer: ``layers`` ``ResidualAttentionBlock``s sharing ``attn_mask``, with CLIP's initialization;
    ``use_checkpoint`` recomputes each block's activations in the backward pass to save memory.
    """

    def __init__(
        self,
        width: int,
        layers: int,
        heads: int,
        attn_mask: torch.Tensor = None,
        use_checkpoint=False,
    ):
        super().__init__()
        self.width = width
        self.layers = layers
        self.resblocks = nn.Sequential(
            *[ResidualAttentionBlock(width, heads, attn_mask) for _ in range(layers)]
        )
        proj_std = (self.width**-0.5) * ((2 * self.layers) ** -0.5)
        attn_std = self.width**-0.5
        fc_std = (2 * self.width) ** -0.5
        for block in self.resblocks:
            nn.init.normal_(block.attn.in_proj_weight, std=attn_std)
            nn.init.normal_(block.attn.out_proj.weight, std=proj_std)
            nn.init.normal_(block.mlp.c_fc.weight, std=fc_std)
            nn.init.normal_(block.mlp.c_proj.weight, std=proj_std)

        self.use_checkpoint = use_checkpoint

    def forward(self, x: torch.Tensor):
        """``x`` (L, N, width) through every block -> (L, N, width)."""
        for resblock in self.resblocks:
            if self.use_checkpoint:
                x = checkpoint.checkpoint(resblock, x)
            else:
                x = resblock(x)
        return x


class TextTransformer(nn.Module):
    """CLIP's text encoder: token and learned positional embeddings, a causal transformer of ``width // 64`` heads,
    a final LayerNorm, and each sequence's feature at its end-of-text token.
    """

    def __init__(
        self,
        context_length: int,
        width: int,
        layers: int,
        vocab_size,
        use_checkpoint=False,
    ):

        super().__init__()
        heads = width // 64
        self.context_length = context_length
        self.width = width
        self.transformer = Transformer(
            width=width,
            layers=layers,
            heads=heads,
            attn_mask=self.build_attention_mask(),
            use_checkpoint=use_checkpoint,
        )

        self.positional_embedding = nn.Parameter(
            torch.empty(self.context_length, width)
        )
        self.ln_final = nn.LayerNorm(width)
        self.token_embedding = nn.Embedding(vocab_size, width)
        nn.init.normal_(self.token_embedding.weight, std=0.02)

        # initialization
        nn.init.normal_(self.positional_embedding, std=0.01)

    def build_attention_mask(self):
        """The additive causal mask (context_length, context_length): -inf above the diagonal, 0 elsewhere."""
        # pytorch uses additive attention mask; fill with -inf
        mask = torch.empty(self.context_length, self.context_length)
        mask.fill_(float("-inf"))
        mask.triu_(1)  # zero out the lower diagonal
        return mask

    def forward(self, text):
        """Token ids (B, context_length) -> (B, width) features at each sequence's first highest id, CLIP's
        end-of-text token (also with ``eos`` padding, whose pads come after it).
        """
        x = self.token_embedding(text)
        x = x + self.positional_embedding
        x = x.permute(1, 0, 2)  # NLD -> LND
        x = self.transformer(x)
        x = x.permute(1, 0, 2)  # LND -> NLD
        x = self.ln_final(x)

        # x.shape = [batch_size, n_ctx, transformer.width]
        # take features from the eot embedding (eot_token is the highest number in each sequence)
        x = x[torch.arange(x.shape[0]), text.argmax(dim=-1)]

        return x
