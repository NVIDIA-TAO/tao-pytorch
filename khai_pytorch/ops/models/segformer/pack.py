# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""SegFormer as a KHAI model pack: its DEFT components and how to build the model.

Layout (shared by every pack): ``dataloader/`` data processing, ``model/`` network,
``utils/`` helpers, ``scripts/`` the component subclasses and their command lines.
"""
import random

import numpy as np
import torch

from khai_pytorch.ops.models.segformer.model import load_network
from khai_pytorch.ops.pack import ModelPack
class SegFormerPack(ModelPack):
    """SegFormer components by name, plus how to build the network from a checkpoint.

    The runtime calls ``load`` (``build_model``) before the components run; ``build_model`` sets ``device``, where the
    components put their inputs, and ``load_report``.
    """

    data_module_class = ".dataloader:SegFormerDataModule"
    inferencer_class = ".scripts.inference:SegFormerInferencer"
    evaluator_class = ".scripts.evaluate:SegFormerEvaluator"
    trainer_class = ".scripts.train:SegFormerTrainer"
    data_enhancer_class = ".scripts.enhance:SegFormerDataEnhancer"
    device = None  # Set by build_model.
    load_report = None

    def build_model(self, checkpoint):
        """The network from ``checkpoint`` on the configured device (default ``cuda``), in eval mode.

        Seeds Python, NumPy and torch from ``seed`` before building the network. The ``{loaded, kept_initialized}``
        counts stay on the pack (``load_report``). RuntimeError when CUDA is configured but unavailable.
        """
        self.device = torch.device(self.config.get("device", "cuda"))
        if self.device.type == "cuda" and not torch.cuda.is_available():
            raise RuntimeError("CUDA initialization failed; the GPU is not ready for a job")
        seed = self.config["seed"]
        random.seed(seed)
        np.random.seed(seed)
        torch.manual_seed(seed)
        network, self.load_report = load_network(checkpoint, self.config, self.device)
        return network.eval()
