# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""FoundationStereo stereo depth: disparity from a rectified image pair, with the shared KHAI scoring."""
from pathlib import Path
from typing import Any

from khai.core.cv.vocab import Operation

from khai_pytorch.ops.pack import ModelPack
from khai_pytorch.ops.models.foundation_stereo.utils.experiment import (
    build_architecture,
    build_model,
    execution_device,
    validate_experiment,
)


class FoundationStereoPack(ModelPack):
    """Shared stereo runtime; Fast FoundationStereo specializes the network and its configuration, not the worker
    lifecycle.
    """

    data_module_class = "khai_pytorch.ops.models.foundation_stereo.dataloader:FoundationStereoDataModule"
    inferencer_class = "khai_pytorch.ops.models.foundation_stereo.scripts.inference:FoundationStereoInferencer"
    evaluator_class = "khai_pytorch.ops.models.foundation_stereo.scripts.evaluate:FoundationStereoEvaluator"
    exporter_class = "khai_pytorch.ops.models.foundation_stereo.scripts.export:FoundationStereoExporter"
    network = "foundation_stereo"   # the key of ``model.NETWORKS`` this pack builds
    device = None                   # set by ``build_model``: where the components put their inputs
    export_mode = False             # set by ``prepare``: build the graph-traceable network for export

    def prepare(self, operation: str) -> None:
        """Export traces on its own device (``export.on_cpu`` / ``export.gpu_id``) with the traceable attention."""
        if operation == Operation.EXPORT:
            options = self.config["export"]
            self.config["device"] = "cpu" if options["on_cpu"] else f"cuda:{options['gpu_id']}"
            self.export_mode = True

    def build_model(self, checkpoint: str | Path) -> Any:
        """The network with ``checkpoint`` loaded, on the configured device, in eval mode."""
        self.checkpoint = Path(checkpoint)
        self.device = execution_device(self.config)
        return build_model(self.network, self.config, checkpoint, self.export_mode)

    def build_architecture(self) -> Any:
        """The network without trained weights, on the execution device (a quantized checkpoint fills it)."""
        self.device = execution_device(self.config)
        return build_architecture(self.network, self.config, self.export_mode)

    def selfcheck(self) -> dict[str, Any]:
        """Check the configuration and the device without allocating model weights."""
        try:
            validate_experiment(self.config)
            device = execution_device(self.config)
        except (KeyError, TypeError, ValueError, RuntimeError) as error:
            return {"facts": {}, "blockers": [str(error)]}
        return {"facts": {"network": self.network, "device": str(device),
                          "max_disparity": self.config["model"]["max_disparity"]}, "blockers": []}
