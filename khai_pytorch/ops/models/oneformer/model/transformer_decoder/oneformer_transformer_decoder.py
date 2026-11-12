# Ported for KHAI from NVIDIA TAO PyTorch (nvidia_tao_pytorch/cv/oneformer/model/transformer_decoder/oneformer_transformer_decoder.py), Apache-2.0.
# Changes: relative imports.
# SPDX-FileCopyrightText: Copyright (c) 2025 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""OneFormer's task-conditioned transformer decoder with multi-scale masked attention (Mask2Former layers);
sequence-first (S, B, C) tensors inside.
"""

import logging
from typing import Optional
import torch
from torch import nn, Tensor
from torch.nn import functional as F
from khai_pytorch.ops.models.oneformer.model.transformer_decoder.position_encoding import (
    PositionEmbeddingSine,
)
from khai_pytorch.ops.models.oneformer.model.transformer_decoder.transformer import (
    Transformer,
)


def build_transformer_decoder(cfg, in_channels, mask_classification=True):
    """The ``ContrastiveMultiScaleMaskedTransformerDecoder`` that ``cfg.model`` configures over ``in_channels``-wide
    pixel-decoder maps; ValueError for another ``one_former.transformer_decoder_name``.
    """
    name = cfg.model.one_former.transformer_decoder_name
    if name == "ContrastiveMultiScaleMaskedTransformerDecoder":
        kwargs = ContrastiveMultiScaleMaskedTransformerDecoder.from_config(
            cfg, in_channels, mask_classification
        )
        return ContrastiveMultiScaleMaskedTransformerDecoder(  # pylint: disable=missing-kwoa
            **kwargs
        )
    raise ValueError(f"Unknown transformer decoder: {name}")


def configurable(init_method):
    """detectron2's ``@configurable``: lets ``__init__`` also be called with a config object first."""
    def wrapped_init(self, *args, **kwargs):
        """Given a config (an object with ``model``) first, call ``__init__`` with ``from_config(cfg, *rest)``
        updated by ``kwargs``; otherwise pass the arguments through.
        """
        if len(args) > 0 and hasattr(args[0], "model"):
            cfg = args[0]
            remaining_args = args[1:]
            from_config_kwargs = self.__class__.from_config(cfg, *remaining_args)
            from_config_kwargs.update(kwargs)
            init_method(self, **from_config_kwargs)
        else:
            init_method(self, *args, **kwargs)

    return wrapped_init


def xavier_fill(module):
    """Xavier-uniform weight and zero bias, where ``module`` has them."""
    if hasattr(module, "weight") and module.weight is not None:
        nn.init.xavier_uniform_(module.weight)
    if hasattr(module, "bias") and module.bias is not None:
        nn.init.constant_(module.bias, 0)


class SelfAttentionLayer(nn.Module):
    """Mask2Former's query self-attention block: attention with positions added to queries and keys, dropout and
    residual, LayerNorm after (or before, when ``normalize_before``). ``activation`` is unused.
    """

    def __init__(
        self, d_model, nhead, dropout=0.0, activation="relu", normalize_before=False
    ):
        super().__init__()
        self.self_attn = nn.MultiheadAttention(d_model, nhead, dropout=dropout)
        self.norm = nn.LayerNorm(d_model)
        self.dropout = nn.Dropout(dropout)
        self.activation = _get_activation_fn(activation)
        self.normalize_before = normalize_before
        self._reset_parameters()

    def _reset_parameters(self):
        """Xavier init of every weight matrix."""
        for p in self.parameters():
            if p.dim() > 1:
                nn.init.xavier_uniform_(p)

    def with_pos_embed(self, tensor, pos: Optional[Tensor]):
        """``tensor + pos``, or ``tensor`` when ``pos`` is None."""
        return tensor if pos is None else tensor + pos

    def forward_post(
        self,
        tgt,
        tgt_mask: Optional[Tensor] = None,
        tgt_key_padding_mask: Optional[Tensor] = None,
        query_pos: Optional[Tensor] = None,
    ):
        """Self-attention and residual, then LayerNorm."""
        q = k = self.with_pos_embed(tgt, query_pos)
        tgt2 = self.self_attn(
            q, k, value=tgt, attn_mask=tgt_mask, key_padding_mask=tgt_key_padding_mask
        )[0]
        tgt = tgt + self.dropout(tgt2)
        tgt = self.norm(tgt)
        return tgt

    def forward_pre(
        self,
        tgt,
        tgt_mask: Optional[Tensor] = None,
        tgt_key_padding_mask: Optional[Tensor] = None,
        query_pos: Optional[Tensor] = None,
    ):
        """LayerNorm, then self-attention and residual."""
        tgt2 = self.norm(tgt)
        q = k = self.with_pos_embed(tgt2, query_pos)
        tgt2 = self.self_attn(
            q, k, value=tgt2, attn_mask=tgt_mask, key_padding_mask=tgt_key_padding_mask
        )[0]
        tgt = tgt + self.dropout(tgt2)
        return tgt

    def forward(
        self,
        tgt,
        tgt_mask: Optional[Tensor] = None,
        tgt_key_padding_mask: Optional[Tensor] = None,
        query_pos: Optional[Tensor] = None,
    ):
        """Queries ``tgt`` (Q, B, C) -> (Q, B, C) after one self-attention block."""
        if self.normalize_before:
            return self.forward_pre(tgt, tgt_mask, tgt_key_padding_mask, query_pos)
        return self.forward_post(tgt, tgt_mask, tgt_key_padding_mask, query_pos)


class CrossAttentionLayer(nn.Module):
    """Mask2Former's masked cross-attention block: queries attend to a feature map (positions added to both),
    dropout and residual, LayerNorm after (or before, when ``normalize_before``). ``activation`` is unused.
    """

    def __init__(
        self, d_model, nhead, dropout=0.0, activation="relu", normalize_before=False
    ):
        super().__init__()
        self.multihead_attn = nn.MultiheadAttention(d_model, nhead, dropout=dropout)
        self.norm = nn.LayerNorm(d_model)
        self.dropout = nn.Dropout(dropout)
        self.activation = _get_activation_fn(activation)
        self.normalize_before = normalize_before
        self._reset_parameters()

    def _reset_parameters(self):
        """Xavier init of every weight matrix."""
        for p in self.parameters():
            if p.dim() > 1:
                nn.init.xavier_uniform_(p)

    def with_pos_embed(self, tensor, pos: Optional[Tensor]):
        """``tensor + pos``, or ``tensor`` when ``pos`` is None."""
        return tensor if pos is None else tensor + pos

    def forward_post(
        self,
        tgt,
        memory,
        memory_mask: Optional[Tensor] = None,
        memory_key_padding_mask: Optional[Tensor] = None,
        pos: Optional[Tensor] = None,
        query_pos: Optional[Tensor] = None,
    ):
        """Cross-attention to ``memory`` and residual, then LayerNorm."""
        tgt2 = self.multihead_attn(
            query=self.with_pos_embed(tgt, query_pos),
            key=self.with_pos_embed(memory, pos),
            value=memory,
            attn_mask=memory_mask,
            key_padding_mask=memory_key_padding_mask,
        )[0]
        tgt = tgt + self.dropout(tgt2)
        tgt = self.norm(tgt)
        return tgt

    def forward_pre(
        self,
        tgt,
        memory,
        memory_mask: Optional[Tensor] = None,
        memory_key_padding_mask: Optional[Tensor] = None,
        pos: Optional[Tensor] = None,
        query_pos: Optional[Tensor] = None,
    ):
        """LayerNorm, then cross-attention to ``memory`` and residual."""
        tgt2 = self.norm(tgt)
        tgt2 = self.multihead_attn(
            query=self.with_pos_embed(tgt2, query_pos),
            key=self.with_pos_embed(memory, pos),
            value=memory,
            attn_mask=memory_mask,
            key_padding_mask=memory_key_padding_mask,
        )[0]
        tgt = tgt + self.dropout(tgt2)
        return tgt

    def forward(
        self,
        tgt,
        memory,
        memory_mask: Optional[Tensor] = None,
        memory_key_padding_mask: Optional[Tensor] = None,
        pos: Optional[Tensor] = None,
        query_pos: Optional[Tensor] = None,
    ):
        """Queries ``tgt`` (Q, B, C) attending to ``memory`` (HW, B, C) -> (Q, B, C); ``memory_mask``
        (B * heads, Q, HW) is True where attention is blocked.
        """
        if self.normalize_before:
            return self.forward_pre(
                tgt, memory, memory_mask, memory_key_padding_mask, pos, query_pos
            )
        return self.forward_post(
            tgt, memory, memory_mask, memory_key_padding_mask, pos, query_pos
        )


class FFNLayer(nn.Module):
    """Mask2Former's feed-forward block: linear, activation, dropout, linear, dropout and residual, LayerNorm after
    (or before, when ``normalize_before``).
    """

    def __init__(
        self,
        d_model,
        dim_feedforward=2048,
        dropout=0.0,
        activation="relu",
        normalize_before=False,
    ):
        super().__init__()
        self.linear1 = nn.Linear(d_model, dim_feedforward)
        self.dropout = nn.Dropout(dropout)
        self.linear2 = nn.Linear(dim_feedforward, d_model)
        self.norm = nn.LayerNorm(d_model)
        self.activation = _get_activation_fn(activation)
        self.normalize_before = normalize_before
        self._reset_parameters()

    def _reset_parameters(self):
        """Xavier init of every weight matrix."""
        for p in self.parameters():
            if p.dim() > 1:
                nn.init.xavier_uniform_(p)

    def with_pos_embed(self, tensor, pos: Optional[Tensor]):
        """``tensor + pos``, or ``tensor`` when ``pos`` is None."""
        return tensor if pos is None else tensor + pos

    def forward_post(self, tgt):
        """Feed-forward and residual, then LayerNorm."""
        tgt2 = self.linear2(self.dropout(self.activation(self.linear1(tgt))))
        tgt = tgt + self.dropout(tgt2)
        tgt = self.norm(tgt)
        return tgt

    def forward_pre(self, tgt):
        """LayerNorm, then feed-forward and residual."""
        tgt2 = self.norm(tgt)
        tgt2 = self.linear2(self.dropout(self.activation(self.linear1(tgt2))))
        tgt = tgt + self.dropout(tgt2)
        return tgt

    def forward(self, tgt):
        """``tgt`` (..., C) -> (..., C) after one feed-forward block."""
        if self.normalize_before:
            return self.forward_pre(tgt)
        return self.forward_post(tgt)


def _get_activation_fn(activation):
    """The functional activation named ``relu``, ``gelu`` or ``glu``; RuntimeError for another name."""
    if activation == "relu":
        return F.relu
    if activation == "gelu":
        return F.gelu
    if activation == "glu":
        return F.glu
    raise RuntimeError(f"activation should be relu/gelu, not {activation}.")


class MLP(nn.Module):
    """``num_layers`` linear layers with ReLU between them: ``input_dim`` -> ``hidden_dim`` ... -> ``output_dim``."""

    def __init__(self, input_dim, hidden_dim, output_dim, num_layers):
        super().__init__()
        self.num_layers = num_layers
        h = [hidden_dim] * (num_layers - 1)
        self.layers = nn.ModuleList(
            nn.Linear(n, k) for n, k in zip([input_dim] + h, h + [output_dim])
        )

    def forward(self, x):
        """``x`` (..., input_dim) -> (..., output_dim)."""
        for i, layer in enumerate(self.layers):
            x = F.relu(layer(x)) if i < self.num_layers - 1 else layer(x)
        return x


class ContrastiveMultiScaleMaskedTransformerDecoder(nn.Module):
    """OneFormer's decoder. A class transformer over the mask features decodes ``num_queries - 1`` queries, starting
    from the task token when ``use_task_norm`` (zeros otherwise); with the task token appended they are the initial
    queries, also returned for the contrastive loss.
    ``dec_layers`` rounds of masked cross-attention (over the three multi-scale maps in turn, each query restricted
    to its previous predicted mask), self-attention and FFN refine them, with class and mask predictions before the
    first round and after each. Only mask classification is supported (``mask_classification`` must be True).
    """

    _version = 2

    def _load_from_state_dict(
        self,
        state_dict,
        prefix,
        local_metadata,
        strict,
        missing_keys,
        unexpected_keys,
        error_msgs,
    ):
        """Mask2Former's legacy rename of ``static_query`` keys to ``query_feat`` (pre-version-2 state dicts, with a
        warning). It skips ``nn.Module``'s own loading, harmless because every tensor here lives in a submodule.
        """
        version = local_metadata.get("version", None)
        if version is None or version < 2:
            scratch = True
            logger = logging.getLogger(__name__)
            for k in list(state_dict.keys()):
                newk = k
                if "static_query" in k:
                    newk = k.replace("static_query", "query_feat")
                if newk != k:
                    state_dict[newk] = state_dict[k]
                    del state_dict[k]
                    scratch = False
            if not scratch:
                logger.warning(
                    f"Weight format of {self.__class__.__name__} have changed! "
                    "Please upgrade your models. Applying automatic conversion now ..."
                )

    @configurable
    def __init__(
        self,
        in_channels,
        mask_classification=True,
        *,
        num_classes: int,
        hidden_dim: int,
        num_queries: int,
        nheads: int,
        dropout: float,
        dim_feedforward: int,
        enc_layers: int,
        dec_layers: int,
        class_dec_layers: int,
        pre_norm: bool,
        mask_dim: int,
        enforce_input_project: bool,
        use_task_norm: bool,
    ):
        super().__init__()
        assert mask_classification, "Only support mask classification model"
        self.mask_classification = mask_classification
        self.use_task_norm = use_task_norm
        N_steps = hidden_dim // 2
        self.pe_layer = PositionEmbeddingSine(N_steps, normalize=True)
        self.class_transformer = Transformer(
            d_model=hidden_dim,
            dropout=dropout,
            nhead=nheads,
            dim_feedforward=dim_feedforward,
            num_encoder_layers=enc_layers,
            num_decoder_layers=class_dec_layers,
            normalize_before=pre_norm,
            return_intermediate_dec=False,
        )
        self.num_heads = nheads
        self.num_layers = dec_layers
        self.transformer_self_attention_layers = nn.ModuleList()
        self.transformer_cross_attention_layers = nn.ModuleList()
        self.transformer_ffn_layers = nn.ModuleList()
        for _ in range(self.num_layers):
            self.transformer_self_attention_layers.append(
                SelfAttentionLayer(
                    d_model=hidden_dim,
                    nhead=nheads,
                    dropout=0.0,
                    normalize_before=pre_norm,
                )
            )
            self.transformer_cross_attention_layers.append(
                CrossAttentionLayer(
                    d_model=hidden_dim,
                    nhead=nheads,
                    dropout=0.0,
                    normalize_before=pre_norm,
                )
            )
            self.transformer_ffn_layers.append(
                FFNLayer(
                    d_model=hidden_dim,
                    dim_feedforward=dim_feedforward,
                    dropout=0.0,
                    normalize_before=pre_norm,
                )
            )
        self.decoder_norm = nn.LayerNorm(hidden_dim)
        self.num_queries = num_queries
        self.query_embed = nn.Embedding(num_queries, hidden_dim)
        self.num_feature_levels = 3
        self.level_embed = nn.Embedding(self.num_feature_levels, hidden_dim)
        self.input_proj = nn.ModuleList()
        for _ in range(self.num_feature_levels):
            if in_channels != hidden_dim or enforce_input_project:
                conv_layer = nn.Conv2d(in_channels, hidden_dim, kernel_size=1)
                xavier_fill(conv_layer)
                self.input_proj.append(conv_layer)
            else:
                self.input_proj.append(nn.Sequential())
        self.class_input_proj = nn.Conv2d(in_channels, hidden_dim, kernel_size=1)
        xavier_fill(self.class_input_proj)
        if self.mask_classification:
            self.class_embed = nn.Linear(hidden_dim, num_classes + 1)
        self.mask_embed = MLP(hidden_dim, hidden_dim, mask_dim, 3)

    @classmethod
    def from_config(cls, cfg, in_channels, mask_classification):
        """``__init__`` keywords from ``cfg.model`` (``one_former``, ``sem_seg_head``); ``one_former.dec_layers``
        counts the initial prediction too, so the decoder gets ``dec_layers - 1`` layers.
        """
        ret = {}
        ret["in_channels"] = in_channels
        ret["mask_classification"] = mask_classification
        ret["num_classes"] = cfg.model.sem_seg_head.num_classes
        ret["hidden_dim"] = cfg.model.one_former.hidden_dim
        ret["num_queries"] = cfg.model.one_former.num_object_queries
        ret["nheads"] = cfg.model.one_former.nheads
        ret["dim_feedforward"] = cfg.model.one_former.dim_feedforward
        assert cfg.model.one_former.dec_layers >= 1
        ret["dec_layers"] = cfg.model.one_former.dec_layers - 1
        ret["class_dec_layers"] = cfg.model.one_former.class_dec_layers
        ret["enc_layers"] = cfg.model.one_former.enc_layers
        ret["dropout"] = cfg.model.one_former.dropout
        ret["pre_norm"] = cfg.model.one_former.pre_norm
        ret["enforce_input_project"] = cfg.model.one_former.enforce_input_proj
        ret["mask_dim"] = cfg.model.sem_seg_head.mask_dim
        ret["use_task_norm"] = cfg.model.one_former.use_task_norm
        return ret

    def forward(self, x, mask_features, tasks, mask=None):
        """Three multi-scale maps ``x`` (coarsest first), ``mask_features`` (B, mask_dim, H/4, W/4) and ``tasks``
        (B, hidden) -> ``pred_logits`` (B, Q, num_classes + 1), ``pred_masks`` (B, Q, H/4, W/4), ``aux_outputs`` (the
        same two for every earlier prediction) and ``contrastive_logits`` (B, Q, hidden), the initial queries.
        ``mask`` is ignored.
        """
        assert len(x) == self.num_feature_levels
        src = []
        pos = []
        size_list = []
        del mask
        for i in range(self.num_feature_levels):
            size_list.append(x[i].shape[-2:])
            pos.append(self.pe_layer(x[i], None).flatten(2))
            src.append(
                self.input_proj[i](x[i]).flatten(2) +
                self.level_embed.weight[i][None, :, None]
            )
            pos[-1] = pos[-1].permute(2, 0, 1)
            src[-1] = src[-1].permute(2, 0, 1)
        _, bs, _ = src[0].shape
        query_embed = self.query_embed.weight.unsqueeze(1).repeat(1, bs, 1)
        tasks = tasks.unsqueeze(0)
        if self.use_task_norm:
            tasks = self.decoder_norm(tasks)
        feats = self.pe_layer(mask_features, None)
        out_t, _ = self.class_transformer(
            feats,
            None,
            self.query_embed.weight[:-1],
            self.class_input_proj(mask_features),
            tasks if self.use_task_norm else None,
        )
        out_t = out_t[0].permute(1, 0, 2)
        out = torch.cat([out_t, tasks], dim=0)
        output = out.clone()
        predictions_class = []
        predictions_mask = []
        outputs_class, outputs_mask, attn_mask = self.forward_prediction_heads(
            output, mask_features, attn_mask_target_size=size_list[0], i=0
        )
        predictions_class.append(outputs_class)
        predictions_mask.append(outputs_mask)
        for i in range(self.num_layers):
            level_index = i % self.num_feature_levels
            attn_mask[torch.where(attn_mask.sum(-1) == attn_mask.shape[-1])] = False
            output = self.transformer_cross_attention_layers[i](
                output,
                src[level_index],
                memory_mask=attn_mask,
                memory_key_padding_mask=None,
                pos=pos[level_index],
                query_pos=query_embed,
            )
            output = self.transformer_self_attention_layers[i](
                output, tgt_mask=None, tgt_key_padding_mask=None, query_pos=query_embed
            )
            output = self.transformer_ffn_layers[i](output)
            outputs_class, outputs_mask, attn_mask = self.forward_prediction_heads(
                output,
                mask_features,
                attn_mask_target_size=size_list[(i + 1) % self.num_feature_levels],
                i=i + 1,
            )
            predictions_class.append(outputs_class)
            predictions_mask.append(outputs_mask)
        assert len(predictions_class) == self.num_layers + 1
        query_class = out.permute(1, 0, 2)
        out = {
            "contrastive_logits": query_class,
            "pred_logits": predictions_class[-1],
            "pred_masks": predictions_mask[-1],
            "aux_outputs": self._set_aux_loss(
                predictions_class if self.mask_classification else None,
                predictions_mask,
            ),
        }
        return out

    def forward_prediction_heads(self, output, mask_features, attn_mask_target_size, i):
        """Queries (Q, B, C) -> class logits (B, Q, num_classes + 1), mask logits (B, Q, H/4, W/4) and the next
        round's attention mask (B * heads, Q, h*w at ``attn_mask_target_size``), True where the predicted mask
        probability is below 0.5. ``i`` is unused.
        """
        decoder_output = self.decoder_norm(output)
        decoder_output = decoder_output.transpose(0, 1)
        outputs_class = self.class_embed(decoder_output)
        mask_embed = self.mask_embed(decoder_output)
        outputs_mask = torch.einsum("bqc,bchw->bqhw", mask_embed, mask_features)
        attn_mask = F.interpolate(
            outputs_mask,
            size=attn_mask_target_size,
            mode="bilinear",
            align_corners=False,
        )
        attn_mask = (
            attn_mask.sigmoid()
            .flatten(2)
            .unsqueeze(1)
            .repeat(1, self.num_heads, 1, 1)
            .flatten(0, 1) <
            0.5
        ).bool()
        attn_mask = attn_mask.detach()
        return outputs_class, outputs_mask, attn_mask

    @torch.jit.unused
    def _set_aux_loss(self, outputs_class, outputs_seg_masks):
        """Every prediction but the last as ``{"pred_logits", "pred_masks"}`` dicts, for deep supervision."""
        if self.mask_classification:
            aux_list = [
                {"pred_logits": a, "pred_masks": b}
                for a, b in zip(outputs_class[:-1], outputs_seg_masks[:-1])
            ]
        else:
            aux_list = [{"pred_masks": b} for b, in outputs_seg_masks[:-1]]
        return aux_list
