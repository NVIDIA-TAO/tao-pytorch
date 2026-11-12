# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""KHAI entry points into the network: strict checkpoint loading, one forward step, output decoding.

The other modules in ``model/`` are adapted upstream network code (see README.md);
this file is the small KHAI-authored surface the scripts use.
"""
import torch

from khai_pytorch.ops.models.mask_grounding_dino.model.build import MaskGDINOModel
from khai_pytorch.ops.models.mask_grounding_dino.model.post_process import PostProcess
from khai_pytorch.ops.models.mask_grounding_dino.model.text.bertwraper import generate_masks_with_special_tokens_and_transfer_map


def load_model(checkpoint, config, device):
    """``MaskGDINOModel`` from ``config['model']`` with a complete, compatible state dict, on ``device``.

    Plain state dicts of the previous Lightning wrapper (``model.model.`` keys) lose one prefix. Raises
    ``ValueError`` without ``model.text_encoder_type``, for a state dict that is empty or holds non-tensors, or for a
    checkpoint whose ``khai_model`` names another model.
    """
    options = dict(config.get('model', {}))
    if not options.get('text_encoder_type'):
        raise ValueError("Configure the local BERT asset directory")
    value = torch.load(checkpoint, map_location='cpu', weights_only=True)
    state = value.get('state_dict', value) if isinstance(value, dict) else None
    if not isinstance(state, dict) or not state or not all(isinstance(v, torch.Tensor) for v in state.values()):
        raise ValueError("A complete unencrypted MGD state dictionary is required")
    if value.get('khai_model') not in (None, 'mask-grounding-dino'):
        raise ValueError("Checkpoint identifies a different model")
    model = MaskGDINOModel(**options)
    # Plain checkpoints from the previous Lightning wrapper carry one extra prefix.
    if all(k.startswith('model.model.') for k in state):
        state = {k.removeprefix('model.'): v for k, v in state.items()}
    model.load_state_dict(state, strict=True)
    return model.to(device)


def forward(model, tensor, target, training):
    """Tokenize ``target['caption']`` and run the network on one ``load_sample`` image; return ``(outputs, tokenized)``.

    ``training`` runs the training branch, which matches queries to ``target`` (the model needs ``set_matcher``).
    """
    caption = target['caption']
    tokenized = model.model.tokenizer([caption], padding='longest', truncation=True,
                                      max_length=model.model.max_text_len, return_tensors='pt').to(tensor.device)
    attention, positions, _ = generate_masks_with_special_tokens_and_transfer_map(tokenized, model.model.specical_tokens, model.model.tokenizer)
    outputs = model(tensor, input_ids=tokenized['input_ids'], attention_mask=tokenized['attention_mask'],
                    position_ids=positions, token_type_ids=tokenized['token_type_ids'],
                    text_self_attention_masks=attention, one_hot_token=tokenized, captions=[caption],
                    cat_list=[target['cap_list']], targets=[target], is_training=training)
    return outputs, tokenized


def postprocessor(model, config):
    """A ``PostProcess`` with masks, keeping ``num_select`` predictions (default 100, at most the query count)."""
    return PostProcess(num_select=min(config.get('num_select', 100), model.model.num_queries), has_mask=True)
