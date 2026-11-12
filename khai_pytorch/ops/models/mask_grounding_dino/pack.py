# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Mask Grounding DINO as a KHAI model pack: its DEFT components and how to build the model.

Layout (shared by every pack): ``dataloader/`` data processing, ``model/`` network,
``utils/`` helpers, ``scripts/`` the component subclasses and their command lines.
Heavy imports stay inside methods so ``khai-op selfcheck`` can report missing
dependencies instead of failing to import the pack.
"""
from pathlib import Path

import torch

from khai_pytorch.ops.models.mask_grounding_dino.model import load_model
from khai_pytorch.ops.pack import ModelPack
class MaskGroundingDinoPack(ModelPack):
    """Mask Grounding DINO components by name, plus how to build the model and check its local text assets.

    The runtime calls ``load`` (``build_model``) before the components run and ``selfcheck`` for
    ``khai-op selfcheck``.
    """

    data_module_class = ".dataloader:MgdDataModule"
    inferencer_class = ".scripts.inference:MgdInferencer"
    evaluator_class = ".scripts.evaluate:MgdEvaluator"
    trainer_class = ".scripts.train:MgdTrainer"
    data_enhancer_class = ".scripts.enhance:MgdDataEnhancer"
    device = None  # Set by build_model.

    def build_model(self, checkpoint):
        """``load_model`` of ``checkpoint`` on ``config['device']`` (default ``cuda``) in eval mode, after seeding torch
        with ``config['seed']``; sets ``device``, where the data module puts samples. Raises ``RuntimeError`` when CUDA
        is configured but unavailable.
        """
        self.device = torch.device(self.config.get('device', 'cuda'))
        if self.device.type == 'cuda' and not torch.cuda.is_available():
            raise RuntimeError("CUDA initialization failed; the GPU is not ready for a job")
        torch.manual_seed(self.config['seed'])
        model = load_model(checkpoint, self.config, self.device)
        model.eval()
        return model

    def selfcheck(self):
        """Whether ``model.text_encoder_type`` holds the local BERT config, tokenizer and weights; a blocker if not."""
        location = self.config.get('model', {}).get('text_encoder_type')
        text = Path(location) if location else None
        ready = text is not None and text.is_dir() and (text / 'config.json').is_file() and (text / 'tokenizer.json').is_file() and \
            ((text / 'model.safetensors').is_file() or (text / 'pytorch_model.bin').is_file())
        return {'facts': {'text_assets_ready': ready},
                'blockers': [] if ready else ['Local BERT assets are missing; run scripts/setup.py with --download-text']}
