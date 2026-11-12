# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
# Ported for KHAI from NVIDIA TAO PyTorch (nvidia_tao_pytorch/cv/oneformer/model/oneformer_model.py and
# model/pixel_decoder/fpn.py build_pixel_decoder), Apache-2.0.
# Changes: Swin backbone only (DiNAT needs the compiled NATTEN; RADIO dropped); the export Postprocessor and the
# unused Base/TransformerEncoder pixel decoders are removed; task and text inputs are token-id tensors prepared by
# the data module (no tokenizer download at import time); einops replaced by reshape.
"""OneFormer: Swin backbone, multi-scale deformable-attention pixel decoder, task-conditioned masked transformer decoder."""
import torch
from torch import nn

from khai_pytorch.ops.models.oneformer.model.backbone.d2_swin import D2SwinTransformer
from khai_pytorch.ops.models.oneformer.model.pixel_decoder.msdeformattn import MSDeformAttnPixelDecoder
from khai_pytorch.ops.models.oneformer.model.transformer_decoder.oneformer_transformer_decoder import MLP, build_transformer_decoder
from khai_pytorch.ops.models.oneformer.model.transformer_decoder.text_transformer import TextTransformer


def build_pixel_decoder(cfg, input_shape):
    """The ``MSDeformAttnPixelDecoder`` that ``cfg.model`` configures; other pixel decoders are refused."""
    if cfg.model.sem_seg_head.pixel_decoder_name != "MSDeformAttnPixelDecoder":
        raise ValueError("Only MSDeformAttnPixelDecoder is ported (TAO's other pixel decoders do not run)")
    return MSDeformAttnPixelDecoder(
        input_shape=input_shape,
        transformer_dropout=cfg.model.one_former.dropout,
        transformer_nheads=cfg.model.one_former.nheads,
        transformer_dim_feedforward=1024,  # Fixed in TAO and the original OneFormer.
        transformer_enc_layers=cfg.model.sem_seg_head.transformer_enc_layers,
        conv_dim=cfg.model.sem_seg_head.convs_dim,
        mask_dim=cfg.model.sem_seg_head.mask_dim,
        transformer_in_features=cfg.model.sem_seg_head.in_features,
        common_stride=cfg.model.sem_seg_head.common_stride,
        norm=cfg.model.sem_seg_head.norm,
    )


class OneFormerHead(nn.Module):
    """Pixel decoder + contrastive multi-scale masked transformer decoder; ValueError unless
    ``one_former.transformer_in_feature`` is ``multi_scale_pixel_decoder``.
    """

    def __init__(self, cfg, input_shape):
        super().__init__()
        self.pixel_decoder = build_pixel_decoder(cfg, input_shape)
        if cfg.model.one_former.transformer_in_feature != "multi_scale_pixel_decoder":
            raise ValueError("Only transformer_in_feature 'multi_scale_pixel_decoder' is ported")
        self.predictor = build_transformer_decoder(cfg, cfg.model.sem_seg_head.convs_dim, mask_classification=True)
        self.num_classes = cfg.model.sem_seg_head.num_classes

    def forward(self, features, tasks, mask=None):
        """Backbone features (``res2``..``res5``) and task embeddings (B, hidden) -> the transformer decoder's
        outputs (``pred_logits``, ``pred_masks``, ``aux_outputs``, ``contrastive_logits``); ``mask`` is ignored.
        """
        mask_features, _, multi_scale_features = self.pixel_decoder.forward_features(features)
        return self.predictor(multi_scale_features, mask_features, tasks, mask)


class OneFormerModel(nn.Module):
    """OneFormer built from the TAO-shaped ``cfg``: ``D2SwinTransformer`` (any other backbone raises
    NotImplementedError), ``OneFormerHead``, the task MLP and, when ``text_encoder.context_length`` > 0, the text
    encoder and projector with ``n_ctx`` learned prompt-context embeddings.

    ``forward(inputs, tasks, texts=None)``: ``inputs`` normalized images (B, 3, H, W) with H, W multiples of 32;
    ``tasks`` (B, task_seq_len) CLIP token ids (as floats, fed to the task MLP); ``texts`` (B, N, max_seq_len) for the
    training-time contrastive loss.
    """

    def __init__(self, cfg):
        super().__init__()
        self.cfg = cfg
        if cfg.model.backbone.name != "D2SwinTransformer":
            raise NotImplementedError(f"Backbone {cfg.model.backbone.name} is not ported; use D2SwinTransformer")
        self.backbone = D2SwinTransformer(cfg, input_shape=None)
        self.backbone_feature_shape = self.backbone.output_shape()
        self.sem_seg_head = OneFormerHead(cfg, self.backbone_feature_shape)
        hidden = cfg.model.one_former.hidden_dim
        self.task_mlp = MLP(cfg.dataset.task_seq_len, hidden, hidden, 2)
        text = cfg.model.get("text_encoder")
        if text is not None and text.context_length > 0:
            self.text_encoder = TextTransformer(context_length=text.context_length, width=text.width,
                                                layers=text.num_layers, vocab_size=text.vocab_size)
            self.text_projector = MLP(self.text_encoder.width, hidden, hidden, text.proj_num_layers)
            self.prompt_ctx = nn.Embedding(text.n_ctx, text.width) if text.n_ctx > 0 else None
        else:
            self.text_encoder = self.text_projector = self.prompt_ctx = None

    def encode_text(self, text):
        """``{"texts": (B, N + n_ctx, hidden)}`` projected features of (B, N, L) token ids (TAO ``encode_text``);
        (B, L) ids give (B, hidden) without the prompt context. ``{"texts": None}`` without a text encoder.
        """
        if self.text_encoder is None:
            return {"texts": None}
        assert text.ndim in [2, 3], text.ndim
        squeeze_dim, num_text = False, 1
        if text.ndim == 3:
            num_text = text.shape[1]
            text = text.reshape(-1, text.shape[-1])
            squeeze_dim = True
        text_x = self.text_projector(self.text_encoder(text))
        if squeeze_dim:
            text_x = text_x.reshape(-1, num_text, text_x.shape[-1])
            if self.prompt_ctx is not None:
                text_ctx = self.prompt_ctx.weight.unsqueeze(0).repeat(text_x.shape[0], 1, 1)
                text_x = torch.cat([text_x, text_ctx], dim=1)
        return {"texts": text_x}

    def forward(self, inputs, tasks, texts=None):
        """``inputs``, ``tasks`` and optional ``texts`` -> the head's outputs: ``pred_logits`` (B, Q, num_classes + 1),
        ``pred_masks`` (B, Q, H/4, W/4), ``aux_outputs`` and ``contrastive_logits`` (B, Q, hidden), plus the encoded
        ``texts`` when given and the model has a text encoder.
        """
        tasks = self.task_mlp(tasks.to(inputs.device, torch.float32))
        text_features = self.encode_text(texts.to(inputs.device)) if texts is not None and self.text_encoder is not None else None
        outputs = self.sem_seg_head(self.backbone(inputs), tasks)
        if text_features is not None:
            outputs.update(text_features)
        return outputs


def semantic_inference(mask_cls, mask_pred):
    """TAO/OneFormer semantic combination: class probabilities without no-object, times mask probabilities.

    mask_cls (Q, C+1), mask_pred (Q, H, W) -> (C, H, W) class scores.
    """
    mask_cls = mask_cls.softmax(dim=-1)[..., :-1]
    return torch.einsum("qc,qhw->chw", mask_cls, mask_pred.sigmoid())
