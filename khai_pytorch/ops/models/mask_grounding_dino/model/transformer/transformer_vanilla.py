# Modified for KHAI: standalone imports and runtime, 2026. See LICENSE and NOTICE.
# SPDX-FileCopyrightText: Copyright (c) 2024 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""The text self-attention layer of the Grounding DINO encoder (``TransformerEncoderLayer``)."""

from typing import Optional

from torch import Tensor, nn

from khai_pytorch.ops.models.mask_grounding_dino.model.dino_utils import _get_activation_fn


class TransformerEncoderLayer(nn.Module):
    """Post-norm text self-attention layer of the Grounding DINO encoder; tensors are sequence-first (T, B, C)."""

    def __init__(
        self,
        d_model,
        nhead,
        dim_feedforward=2048,
        dropout=0.1,
        activation="relu",
        normalize_before=False,
    ):
        """Initialize TransformerEncoderLayer Class.

        Args:
            d_model (int): dimension of the encoder layers.
            nhead (int): number of heads.
            dim_feedforward (int): dimension of FFN.
            dropout (float): dropout ratio.
            activation (str): type of activation.
            normalize_before (bool): ignored; the layer is post-norm.
        """
        super().__init__()
        self.self_attn = nn.MultiheadAttention(d_model, nhead, dropout=dropout)
        # Implementation of Feedforward model
        self.linear1 = nn.Linear(d_model, dim_feedforward)
        self.dropout = nn.Dropout(dropout)
        self.linear2 = nn.Linear(dim_feedforward, d_model)

        self.norm1 = nn.LayerNorm(d_model)
        self.norm2 = nn.LayerNorm(d_model)
        self.dropout1 = nn.Dropout(dropout)
        self.dropout2 = nn.Dropout(dropout)

        self.activation = _get_activation_fn(activation)
        self.normalize_before = normalize_before
        self.nhead = nhead

    def with_pos_embed(self, tensor, pos: Optional[Tensor]):
        """Apply positional embedding."""
        return tensor if pos is None else tensor + pos

    def forward(
        self,
        src,
        src_mask: Optional[Tensor] = None,
        src_key_padding_mask: Optional[Tensor] = None,
        pos: Optional[Tensor] = None,
    ):
        """``src`` (T, B, C) -> (T, B, C): self-attention with ``pos`` on queries and keys, then the FFN.

        ``src_mask`` ((B, T, T) or (B * nhead, T, T), true where attention is blocked) is required. As in
        Grounding DINO, ``src_key_padding_mask`` is not applied: ``src_mask`` already keeps padding out of
        every real token's attention and lets a padding token attend only to itself, so also masking the
        padding keys would leave those rows with no key and a NaN softmax.
        """
        # repeat attn mask
        if src_mask.dim() == 3 and src_mask.shape[0] == src.shape[1]:
            # bs, num_q, num_k
            src_mask = src_mask.repeat(self.nhead, 1, 1)

        q = k = self.with_pos_embed(src, pos)

        src2 = self.self_attn(q, k, value=src, attn_mask=src_mask)[0]

        src = src + self.dropout1(src2)
        src = self.norm1(src)
        src2 = self.linear2(self.dropout(self.activation(self.linear1(src))))
        src = src + self.dropout2(src2)
        src = self.norm2(src)
        return src
