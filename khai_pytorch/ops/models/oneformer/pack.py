# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""OneFormer as a KHAI model pack: its DEFT components and how to build the model.

Layout (shared by every pack): ``dataloader/`` data processing, ``model/`` network,
``utils/`` helpers, ``scripts/`` the component subclasses and their command lines.
"""
from pathlib import Path
import random

import numpy as np
import torch

from khai_pytorch.ops.models.oneformer.model import load_network
from khai_pytorch.ops.pack import ModelPack
class OneFormerPack(ModelPack):
    """OneFormer components by name, plus how to build the network and check its local tokenizer.

    The runtime calls ``load`` (``build_model``) before the components run, and ``selfcheck`` for
    ``khai-op selfcheck``. ``build_model`` sets ``device`` (where the components put their inputs), ``load_report``
    and ``criterion_state`` (the checkpoint's criterion tensors; the trainer restores ``logit_scale`` from them).
    """

    data_module_class = ".dataloader:OneFormerDataModule"
    inferencer_class = ".scripts.inference:OneFormerInferencer"
    evaluator_class = ".scripts.evaluate:OneFormerEvaluator"
    trainer_class = ".scripts.train:OneFormerTrainer"
    data_enhancer_class = ".scripts.enhance:OneFormerDataEnhancer"
    device = None  # Set by build_model.
    load_report = None
    criterion_state = None

    def build_model(self, checkpoint):
        """The network from ``checkpoint`` on the configured device (default ``cuda``), in eval mode.

        Turns TF32 off process-wide and seeds Python, NumPy and torch from ``seed`` before building the network. The
        ``{loaded, kept_initialized}`` counts and the checkpoint's criterion state stay on the pack (``load_report``,
        ``criterion_state``). RuntimeError when CUDA is configured but unavailable.
        """
        self.device = torch.device(self.config.get("device", "cuda"))
        if self.device.type == "cuda" and not torch.cuda.is_available():
            raise RuntimeError("CUDA initialization failed; the GPU is not ready for a job")
        # Full float32 matmuls/convolutions: TF32 rounding is amplified through the 10 decoder layers.
        torch.backends.cuda.matmul.allow_tf32 = torch.backends.cudnn.allow_tf32 = False
        seed = self.config["seed"]
        random.seed(seed)
        np.random.seed(seed)
        torch.manual_seed(seed)
        network, self.load_report, self.criterion_state = load_network(checkpoint, self.config, self.device)
        return network.eval()

    def selfcheck(self):
        """The configured ``tokenizer`` as a fact; a blocker unless that folder holds CLIP's ``vocab.json`` and
        ``merges.txt``.
        """
        tokenizer = self.config.get("tokenizer")
        ready = bool(tokenizer) and all((Path(tokenizer) / name).is_file() for name in ("vocab.json", "merges.txt"))
        return {"facts": {"tokenizer": tokenizer}, "blockers": [] if ready else
                ["config 'tokenizer' must name a local CLIP tokenizer folder (vocab.json, merges.txt); run scripts/setup.py"]}
