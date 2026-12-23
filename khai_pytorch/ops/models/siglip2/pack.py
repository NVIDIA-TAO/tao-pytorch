# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""SigLIP2 image/text operations using the inherited khai experiment configuration."""
from pathlib import Path
from typing import Any

from khai.op.api import MiningBatch

from khai_pytorch.ops.names import StackOperation
from khai_pytorch.ops.models.siglip2.utils.experiment import (
    architecture,
    build_architecture,
    build_model,
    execution_device,
    validate_experiment,
)
from khai_pytorch.ops.pack import ModelPack, ScoreRequest


class SigLIP2Pack(ModelPack):
    """Shared SigLIP2 runtime; PAS specializes configuration, not the worker lifecycle."""

    data_module_class = "khai_pytorch.ops.models.siglip2.dataloader:SigLIP2DataModule"
    inferencer_class = "khai_pytorch.ops.models.siglip2.scripts.inference:SigLIP2Inferencer"
    evaluator_class = "khai_pytorch.ops.models.siglip2.scripts.evaluate:SigLIP2Evaluator"
    trainer_class = "khai_pytorch.ops.models.siglip2.scripts.train:SigLIP2Trainer"
    embedder_class = "khai_pytorch.ops.models.siglip2.scripts.embed:SigLIP2Embedder"
    exporter_class = "khai_pytorch.ops.models.siglip2.scripts.export:SigLIP2Exporter"
    device = None
    quantize_exclude = ("*text_model*",)  # INT8 quantizes the image tower; text queries stay in floating point

    def prepare(self, operation: str) -> None:
        """Export loads the weights straight onto its own device (``export.on_cpu`` / ``export.gpu_id``)."""
        if operation == StackOperation.EXPORT:
            options = self.config["export"]
            self.config["device"] = "cpu" if options["on_cpu"] else f"cuda:{options['gpu_id']}"

    def build_model(self, checkpoint: str | Path) -> Any:
        """Load staged image/text weights and retain the explicitly requested execution device."""
        self.checkpoint = Path(checkpoint)
        self.device = execution_device(self.config)
        return build_model(self.config, checkpoint)

    def build_architecture(self) -> Any:
        """The dual encoder without trained weights, on the execution device (a quantized checkpoint fills it)."""
        self.device = execution_device(self.config)
        return build_architecture(self.config)

    def score(self, request: ScoreRequest) -> MiningBatch:
        """The embedder's hybrid mining scores (``SigLIP2Embedder.score``)."""
        return self.embedder.score(request)

    def selfcheck(self) -> dict[str, Any]:
        """Check config, architecture and processors without allocating model weights."""
        try:
            validate_experiment(self.config)
            execution_device(self.config)
            model_config = architecture(self.config)
            self.data.processor
        except (KeyError, TypeError, ValueError, OSError, ImportError, RuntimeError) as error:
            return {"facts": {}, "blockers": [str(error)]}
        return {"facts": {"architecture": model_config.model_type,
                          "snapshot": self.config["model"]["snapshot"]}, "blockers": []}
