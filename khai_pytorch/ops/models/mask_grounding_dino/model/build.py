# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
# Modified for KHAI: standalone imports and runtime, 2026. See LICENSE and NOTICE.
# Copyright (c) 2024, NVIDIA CORPORATION.  All rights reserved.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""The build nn module model."""

import torch.nn as nn

from khai_pytorch.ops.models.mask_grounding_dino.model.backbone.position_encoding import PositionEmbeddingSineHW, PositionEmbeddingSineHWExport
from khai_pytorch.ops.models.mask_grounding_dino.model.backbone.backbone import Joiner

from khai_pytorch.ops.models.mask_grounding_dino.model.backbone.backbone import Backbone
from khai_pytorch.ops.models.mask_grounding_dino.model.transformer.transformer import Transformer
from khai_pytorch.ops.models.mask_grounding_dino.model.rela import ReLA
from khai_pytorch.ops.models.mask_grounding_dino.model.mask_groundingdino import MaskGroundingDINO


class MaskGDINOModel(nn.Module):
    """The Mask Grounding DINO network as ``self.model`` (``MaskGroundingDINO``), built from ``config['model']`` keys.

    A registered Swin backbone, the sine position embedding, the Grounding DINO transformer and, with
    ``num_region_queries`` > 0, the ``ReLA`` no-target head.
    """

    def __init__(self,
                 hidden_dim=256,
                 dropout=0.0,
                 pretrained_backbone_path=None,
                 backbone='swin_tiny_224_1k',
                 train_backbone=True,
                 num_feature_levels=4,
                 nheads=8,
                 enc_layers=6,
                 dec_layers=6,
                 dim_feedforward=1024,
                 dec_n_points=4,
                 enc_n_points=4,
                 num_queries=300,
                 aux_loss=True,
                 dilation=False,
                 export=False,
                 activation_checkpoint=True,
                 return_interm_indices=[1, 2, 3, 4],
                 pre_norm=False,
                 two_stage_type='standard',
                 embed_init_tgt=True,
                 dec_pred_bbox_embed_share=True,
                 two_stage_bbox_embed_share=False,
                 two_stage_class_embed_share=False,
                 pe_temperatureH=20,
                 pe_temperatureW=20,
                 transformer_activation='relu',
                 use_text_enhancer=True,
                 use_fusion_layer=True,
                 use_text_cross_attention=True,
                 text_dropout=0.0,
                 fusion_dropout=0.0,
                 fusion_droppath=0.1,

                 use_dn=False,
                 dn_number=100,
                 dn_box_noise_scale=1.0,
                 dn_label_noise_ratio=0.5,

                 text_encoder_type='bert-base-uncased',
                 sub_sentence_present=True,
                 log_scale=None,
                 class_embed_bias=False,
                 max_text_len=256,
                 has_mask=True,
                 num_region_queries=100,
                 ):
        """Initialize Mask Grounding DINO Model.

        Args:
            hidden_dim (int): size of the hidden dimension.
            pretrained_backbone_path (str): must be empty; only complete MGD checkpoints load.
            backbone (str): a registered Swin variant (``models/backbones/swin.py`` ``VARIANTS``).
            train_backbone (bool): whether to train backbone or not.
            num_feature_levels (int): Number of levels to extract from the backbone feature maps.
            nheads (int): number of heads.
            enc_layers (int): number of encoder layers.
            dec_layers (int): number of decoder layers.
            dim_feedforward (int): dimension of the feedforward layer.
            dec_n_points (int): number of reference points in the decoder.
            enc_n_points (int): number of reference points in the encoder.
            num_queries (int): number of queries to be used in D-DETR encoder-decoder.
            aux_loss (bool): flag to indicate if auxiliary loss is used.
            dilation (bool): unused.
            export (bool): flag to indicate if the current model is being used for ONNX export.
            activation_checkpoint (bool): flag to indicate if activation checkpointing is used.
            return_interm_indices (list): indices of feature level to use; 4 is an extra level computed from 3.
            pre_norm (bool): must be False: the transformer supports post-norm only.
            two_stage_type (str): ``'no'`` or ``'standard'`` (language-guided query selection).
            embed_init_tgt (bool): whether to add target embedding.
            dec_pred_bbox_embed_share (bool): whether to share embedding for decoder bounding box prediction.
            two_stage_bbox_embed_share (bool): whether to share embedding for two stage bounding box.
            two_stage_class_embed_share (bool): whether to share embedding for two stage classification.
            pe_temperatureH (int): the temperature applied to the height dimension of Positional Sine Embedding.
            pe_temperatureW (int): the temperature applied to the width dimension of Positional Sine Embedding.
            num_region_queries (int): number of region queries for ReLA; 0 builds no ReLA head.
            use_dn, dn_number, dn_box_noise_scale, dn_label_noise_ratio: denoising queries (off unless ``use_dn``).
            text_encoder_type (str): local BERT folder (tokenizer and weights, never downloaded).
            log_scale, class_embed_bias: ``ContrastiveEmbed`` options.
        """
        super(__class__, self).__init__()  # pylint:disable=undefined-variable

        # build positional encoding. only support PositionEmbeddingSine
        if export:
            position_embedding = PositionEmbeddingSineHWExport(hidden_dim // 2,
                                                               temperatureH=pe_temperatureH,
                                                               temperatureW=pe_temperatureW,
                                                               normalize=True)
        else:
            position_embedding = PositionEmbeddingSineHW(hidden_dim // 2,
                                                         temperatureH=pe_temperatureH,
                                                         temperatureW=pe_temperatureW,
                                                         normalize=True)

        # build backbone
        if num_feature_levels != len(return_interm_indices):
            raise ValueError(f"num_feature_levels: {num_feature_levels} does not match the size of "
                             f"return_interm_indices: {return_interm_indices}")

        # Index 4 is not part of the backbone but taken from index 3 with conv 3x3 stride 2
        return_interm_indices = [r for r in return_interm_indices if r != 4]
        backbone_only = Backbone(backbone,
                                 pretrained_backbone_path,
                                 train_backbone,
                                 return_interm_indices,
                                 export,
                                 activation_checkpoint)

        # Keep joiner for backward compatibility
        joined_backbone = Joiner(backbone_only)

        # build tranformer
        transformer = Transformer(
            d_model=hidden_dim,
            dropout=dropout,
            nhead=nheads,
            num_queries=num_queries,
            dim_feedforward=dim_feedforward,
            num_encoder_layers=enc_layers,
            num_decoder_layers=dec_layers,
            normalize_before=pre_norm,
            return_intermediate_dec=True,
            activation=transformer_activation,
            num_feature_levels=num_feature_levels,
            enc_n_points=enc_n_points,
            dec_n_points=dec_n_points,
            learnable_tgt_init=True,
            # two stage
            two_stage_type=two_stage_type,  # ['no', 'standard', 'early']
            embed_init_tgt=embed_init_tgt,
            use_text_enhancer=use_text_enhancer,
            use_fusion_layer=use_fusion_layer,
            use_checkpoint=activation_checkpoint,
            use_text_cross_attention=use_text_cross_attention,
            text_dropout=text_dropout,
            fusion_dropout=fusion_dropout,
            fusion_droppath=fusion_droppath,
        )

        # build rela
        if num_region_queries > 0:
            rela = ReLA(
                num_queries=num_region_queries,
                hidden_dim=hidden_dim,
                nheads=nheads,
                dim_feedforward=dim_feedforward,
                dec_layers=dec_layers,
                pre_norm=pre_norm,
                rla_weight=0.1,
                num_feature_levels=3,
                mask_dim=hidden_dim,
                export=export,
            )
        else:
            rela = None

        # build mask groundingdino model
        self.model = MaskGroundingDINO(
            joined_backbone,
            position_embedding,
            transformer,
            rela=rela,
            num_queries=num_queries,
            aux_loss=aux_loss,
            iter_update=True,
            query_dim=4,
            num_feature_levels=num_feature_levels,
            nheads=nheads,
            dec_pred_bbox_embed_share=dec_pred_bbox_embed_share,
            two_stage_type=two_stage_type,
            two_stage_bbox_embed_share=two_stage_bbox_embed_share,
            two_stage_class_embed_share=two_stage_class_embed_share,
            text_encoder_type=text_encoder_type,
            sub_sentence_present=sub_sentence_present,
            max_text_len=max_text_len,
            export=export,
            dn_number=dn_number if use_dn else 0,
            dn_box_noise_scale=dn_box_noise_scale,
            dn_label_noise_ratio=dn_label_noise_ratio,
            dn_labelbook_size=max_text_len,
            log_scale=log_scale,
            class_embed_bias=class_embed_bias,
        )

    def forward(self, *args, **kwargs):
        """``MaskGroundingDINO.forward``; ``interface.forward`` passes the tokenized caption and targets."""
        x = self.model(*args, **kwargs)
        return x

    def set_matcher(self, matcher):
        """Use ``matcher`` to choose the queries whose masks the training forward predicts."""
        self.model.matcher = matcher
