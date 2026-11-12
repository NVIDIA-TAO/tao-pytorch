# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Exporter: the trained network as an ONNX graph; the core Exporter owns device, checks, placement and export.json.

Usage:
    khai-op export --pack <this folder> --checkpoint model.pth --output out/ [--config config.json]
"""
from pathlib import Path

import torch

from khai_pytorch.ops.components.exporter import Exporter
from khai_pytorch.ops.components.exporter import ExportSpec
from khai_pytorch.ops.scripts import operation_cli

PACK = Path(__file__).resolve().parents[1]


class TemplateExporter(Exporter):
    """The graphs this model deploys: here one, the network on a dummy image batch."""

    def specs(self, model, target):
        """One graph from ``image`` to ``score`` at ``target``; replace the example input with the network's real one."""
        # TODO: the network's real input shape (e.g. from the export section's input_height / input_width).
        image = torch.zeros(1, 3, 8, 8, device=self.device())
        return [ExportSpec(model, (image,), ["image"], ["score"], target.name, static_outputs=("score",))]


def main(argv=None):
    """Command line for ``export`` (KHAI's shared flow); prints the result."""
    operation_cli(PACK, "export", argv)


if __name__ == "__main__":
    main()
