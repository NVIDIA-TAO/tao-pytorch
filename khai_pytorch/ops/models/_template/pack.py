# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""KHAI entry point: this model's DEFT components and how to build the model.

Layout shared by every pack: ``dataloader/`` data processing, ``model/`` network,
``utils/`` helpers, ``scripts/`` one module per DEFT component, ``README.md``.
Components are named as strings so heavy imports wait until they are used.
"""
from khai_pytorch.ops.pack import ModelPack
from .model import load_network
class MyModelPack(ModelPack):
    """The template model: its components by name and how ``build_model`` loads the network."""

    data_module_class = ".dataloader:TemplateDataModule"
    inferencer_class = ".scripts.inference:TemplateInferencer"
    evaluator_class = ".scripts.evaluate:TemplateEvaluator"
    trainer_class = ".scripts.train:TemplateTrainer"
    data_enhancer_class = ".scripts.enhance:TemplateDataEnhancer"
    exporter_class = ".scripts.export:TemplateExporter"

    def build_model(self, checkpoint):
        """``TemplateNetwork`` loaded strictly from ``checkpoint`` on the configured device (default ``cpu``)."""
        return load_network(checkpoint, self.config, self.config.get("device", "cpu"))
