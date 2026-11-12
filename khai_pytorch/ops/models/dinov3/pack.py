# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""DINOv3 as a KHAI model pack: a retrieval image encoder (evaluate, analyze, embed, mine) that fine-tunes (train)."""
import torch

from khai_pytorch.ops.models.dinov3.model import build_encoder
from khai_pytorch.ops.pack import ModelPack
class DINOv3Pack(ModelPack):
    """DINOv3 components by name, plus how to build the encoder from a checkpoint.

    The runtime calls ``load`` (``build_model``) before the components run; ``build_model`` sets ``device``, where the
    inferencer and trainer put their inputs. ``RetrievalTrainer.setup`` seeds training from ``seed``.
    """

    data_module_class = ".dataloader:DINOv3DataModule"
    inferencer_class = ".scripts.inference:DINOv3Inferencer"
    evaluator_class = ".scripts.evaluate:DINOv3Evaluator"
    trainer_class = ".scripts.train:DINOv3Trainer"
    data_enhancer_class = ".scripts.enhance:DINOv3DataEnhancer"
    device = None

    def build_model(self, checkpoint):
        """The ``model.arch`` encoder from ``checkpoint`` in eval mode, on the configured device (default ``cuda``)
        and ``dtype``; RuntimeError when CUDA is configured but unavailable.
        """
        self.device = torch.device(self.config.get("device", "cuda"))
        if self.device.type == "cuda" and not torch.cuda.is_available():
            raise RuntimeError("CUDA initialization failed; the GPU is not ready for a job")
        encoder = build_encoder(self.config["model"]["arch"], checkpoint)
        dtype = {"float32": torch.float32, "bfloat16": torch.bfloat16, "float16": torch.float16}[self.config.get("dtype", "float32")]
        return encoder.to(self.device, dtype).eval()
