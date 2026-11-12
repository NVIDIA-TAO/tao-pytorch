# Modified for KHAI: standalone imports and runtime, 2026. See LICENSE and NOTICE.
# SPDX-FileCopyrightText: Copyright (c) 2023 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

""" Grounding DINO model. """

import copy
import warnings

import torch
from torch import nn

from khai_pytorch.ops.models.mask_grounding_dino.model.dino_utils import MLP

from khai_pytorch.ops.models.mask_grounding_dino.model.text import get_tokenlizer
from khai_pytorch.ops.models.mask_grounding_dino.model.text.bertwraper import BertModelWraper
from khai_pytorch.ops.models.mask_grounding_dino.model.text.text_utils import ContrastiveEmbed


class GroundingDINO(nn.Module):
    """Grounding DINO: a DINO detector whose queries are scored against the caption's BERT tokens.

    The base of ``MaskGroundingDINO``, which overrides ``forward``.
    """

    def __init__(
        self,
        backbone,
        position_embedding,
        transformer,
        num_queries,
        aux_loss=False,
        iter_update=False,
        query_dim=2,
        num_feature_levels=1,
        nheads=8,
        # two stage
        two_stage_type="no",  # ['no', 'standard']
        dec_pred_bbox_embed_share=True,
        two_stage_class_embed_share=True,
        two_stage_bbox_embed_share=True,
        dn_number=0,
        dn_box_noise_scale=1.0,
        dn_label_noise_ratio=0.5,
        dn_labelbook_size=256,
        text_encoder_type="bert-base-uncased",
        sub_sentence_present=True,
        max_text_len=256,
        log_scale=None,
        class_embed_bias=False,
        export=False,
    ):
        """Wire ``backbone`` (``Joiner``), ``position_embedding`` and ``transformer`` to the text encoder and heads.

        BERT's tokenizer and weights load from the local folder ``text_encoder_type`` (pooler frozen) and ``feat_map``
        projects its states to the transformer width. One ``ContrastiveEmbed`` classifier serves every decoder layer,
        and one box MLP too with ``dec_pred_bbox_embed_share``; the transformer's decoder and two-stage selection get
        references to them. ``num_queries`` is the number of decoder queries, ``aux_loss`` adds per-layer outputs and
        ``dn_number`` > 0 enables denoising queries. Only ``query_dim`` 4, ``iter_update`` and ``two_stage_type``
        ``'no'`` or ``'standard'`` are supported.
        """
        super().__init__()
        self.num_queries = num_queries
        self.transformer = transformer
        self.hidden_dim = hidden_dim = transformer.d_model
        self.num_feature_levels = num_feature_levels
        self.nheads = nheads
        self.max_text_len = max_text_len

        # for dn training
        self.dn_number = dn_number
        self.dn_box_noise_scale = dn_box_noise_scale
        self.dn_label_noise_ratio = dn_label_noise_ratio
        self.dn_labelbook_size = dn_labelbook_size

        if self.dn_number > 0:
            self.label_enc = nn.Embedding(dn_labelbook_size + 1, hidden_dim)

        self.sub_sentence_present = sub_sentence_present

        # setting query dim
        self.query_dim = query_dim
        assert query_dim == 4

        # bert
        self.tokenizer = get_tokenlizer.get_tokenlizer(text_encoder_type)
        self.bert = get_tokenlizer.get_pretrained_language_model(text_encoder_type)
        self.bert.pooler.dense.weight.requires_grad_(False)
        self.bert.pooler.dense.bias.requires_grad_(False)
        self.bert = BertModelWraper(bert_model=self.bert)

        self.feat_map = nn.Linear(self.bert.config.hidden_size, self.hidden_dim, bias=True)
        nn.init.constant_(self.feat_map.bias.data, 0)
        nn.init.xavier_uniform_(self.feat_map.weight.data)

        # special tokens
        self.specical_tokens = self.tokenizer.convert_tokens_to_ids(["[CLS]", "[SEP]", ".", "?"])

        self.backbone = backbone

        self.input_proj = self.prepare_channel_mapper(num_feature_levels, hidden_dim, two_stage_type)
        self.position_embedding = position_embedding

        self.aux_loss = aux_loss

        self.aux_loss = aux_loss
        self.export = export
        if self.export:
            warnings.warn("Setting aux_loss to be False for export")
            self.aux_loss = False

        self.box_pred_damping = None

        self.iter_update = iter_update
        assert iter_update, "Why not iter_update?"

        # prepare pred layers
        self.dec_pred_bbox_embed_share = dec_pred_bbox_embed_share
        # prepare class & box embed
        # Bias True is what's different for MM pipeline
        _class_embed = ContrastiveEmbed(max_text_len=self.max_text_len, log_scale=log_scale, bias=class_embed_bias)

        _bbox_embed = MLP(hidden_dim, hidden_dim, 4, 3)
        nn.init.constant_(_bbox_embed.layers[-1].weight.data, 0)
        nn.init.constant_(_bbox_embed.layers[-1].bias.data, 0)

        if dec_pred_bbox_embed_share:
            box_embed_layerlist = [_bbox_embed for i in range(transformer.num_decoder_layers)]
        else:
            box_embed_layerlist = [
                copy.deepcopy(_bbox_embed) for i in range(transformer.num_decoder_layers)
            ]
        class_embed_layerlist = [_class_embed for i in range(transformer.num_decoder_layers)]
        self.bbox_embed = nn.ModuleList(box_embed_layerlist)
        self.class_embed = nn.ModuleList(class_embed_layerlist)
        self.transformer.decoder.bbox_embed = self.bbox_embed
        self.transformer.decoder.class_embed = self.class_embed

        # two stage
        self.two_stage_type = two_stage_type
        assert two_stage_type in ["no", "standard"], "unknown param {} of two_stage_type".format(
            two_stage_type
        )
        if two_stage_type != "no":
            if two_stage_bbox_embed_share:
                assert dec_pred_bbox_embed_share
                self.transformer.enc_out_bbox_embed = _bbox_embed
            else:
                self.transformer.enc_out_bbox_embed = copy.deepcopy(_bbox_embed)

            if two_stage_class_embed_share:
                assert dec_pred_bbox_embed_share
                self.transformer.enc_out_class_embed = _class_embed
            else:
                self.transformer.enc_out_class_embed = copy.deepcopy(_class_embed)

            self.refpoint_embed = None

        self._reset_parameters()

    def prepare_channel_mapper(self, num_feature_levels, hidden_dim, two_stage_type):
        """Input projections to ``hidden_dim``: 1x1 conv + GroupNorm per backbone level, then stride-2 3x3 convs.

        Args:
            num_feature_levels (int): Number of levels to extract from the backbone feature maps.
            two_stage_type (str): type of two stage in Grounding DINO.
            hidden_dim (int): size of the hidden dimension.

        Returns:
            nn.ModuleList of input projection.
        """
        if num_feature_levels > 1:
            num_backbone_outs = len(self.backbone.num_channels)
            input_proj_list = []
            for _ in range(num_backbone_outs):
                in_channels = self.backbone.num_channels[_]
                input_proj_list.append(nn.Sequential(
                    nn.Conv2d(in_channels, hidden_dim, kernel_size=1),
                    nn.GroupNorm(32, hidden_dim),
                ))
            for _ in range(num_feature_levels - num_backbone_outs):
                input_proj_list.append(nn.Sequential(
                    nn.Conv2d(in_channels, hidden_dim, kernel_size=3, stride=2, padding=1),
                    nn.GroupNorm(32, hidden_dim),
                ))
                in_channels = hidden_dim
            return nn.ModuleList(input_proj_list)

        assert two_stage_type == 'no', "two_stage_type should be no if num_feature_levels=1 !!!"
        return nn.ModuleList([
            nn.Sequential(
                nn.Conv2d(self.backbone.num_channels[-1], hidden_dim, kernel_size=1),
                nn.GroupNorm(32, hidden_dim),
            )])

    def _reset_parameters(self):
        """Xavier-uniform weights and zero biases for the input projections."""
        for proj in self.input_proj:
            nn.init.xavier_uniform_(proj[0].weight, gain=1)
            nn.init.constant_(proj[0].bias, 0)

    def init_ref_points(self, use_num_queries):
        """Learnable reference boxes ``refpoint_embed`` (``use_num_queries``, ``query_dim``)."""
        self.refpoint_embed = nn.Embedding(use_num_queries, self.query_dim)

    @torch.jit.unused
    def _set_aux_loss(self, outputs_class, outputs_coord):
        """``{pred_logits, pred_boxes}`` of every decoder layer but the last, for the auxiliary losses."""
        # this is a workaround to make torchscript happy, as torchscript
        # doesn't support dictionary with non-homogeneous values, such
        # as a dict having both a Tensor and a list.
        return [
            {"pred_logits": a, "pred_boxes": b}
            for a, b in zip(outputs_class[:-1], outputs_coord[:-1])
        ]
