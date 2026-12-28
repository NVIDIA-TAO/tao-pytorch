# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Fixed-resolution ONNX export of the stereo pair to a disparity map (the shared ``Exporter``).

Usage:
    khai-op export --model foundation-stereo --checkpoint model.pth --output export/
"""
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import torch
from torch import nn

from khai_pytorch.ops.components.exporter import Exporter, ExportSpec
from khai_pytorch.ops.models.foundation_stereo.utils.experiment import refinement_iterations
from khai_pytorch.ops.scripts import operation_cli

PACK = Path(__file__).resolve().parents[1]
UINT8_PIXELS = "uint8"
PIXEL_RANGE = 256
PIXEL_SCALE = 1.0 / 255.0
ROLES = {"left_image": "image", "right_image": "image", "disparity": "other"}


class Normalize(nn.Module):
    """uint8 pixels to the network's normalized float pixels, inside the graph: ``(pixels * scale - mean) / std``."""

    def __init__(self, scale: float, mean: Sequence[float], std: Sequence[float]) -> None:
        """Keep the rescale factor and the per-channel mean and std."""
        super().__init__()
        self.scale = scale
        self.register_buffer("mean", torch.tensor(list(mean), dtype=torch.float32).view(1, -1, 1, 1), persistent=False)
        self.register_buffer("std", torch.tensor(list(std), dtype=torch.float32).view(1, -1, 1, 1), persistent=False)

    def forward(self, pixels: torch.Tensor) -> torch.Tensor:
        """Scale and normalize ``pixels`` (NCHW uint8) in float32."""
        return (pixels.float() * self.scale - self.mean) / self.std


class StereoExport(nn.Module):
    """The stereo network as one graph: a left and a right image in, the disparity out, with a fixed number of GRU
    iterations; ``pixels`` turns a uint8 image input into network pixels (none: already normalized floats).
    """

    def __init__(self, model: nn.Module, iterations: int, pixels: nn.Module | None = None) -> None:
        """Retain the network, its iteration count and the image input's conversion."""
        super().__init__()
        self.model = model
        self.iterations = iterations
        self.pixels = pixels if pixels is not None else nn.Identity()

    def forward(self, left_image: torch.Tensor, right_image: torch.Tensor) -> torch.Tensor:
        """The disparity (B, 1, H, W) in pixels of the left image."""
        return self.model(self.pixels(left_image), self.pixels(right_image), iters=self.iterations, test_mode=True)


class FoundationStereoExporter(Exporter):
    """One fixed-resolution graph with a dynamic batch (``export.batch_size`` -1); the shared ``Exporter`` traces,
    checks and places it and writes ``export.json``. With ``export.image_input: uint8`` the images are uint8
    pixels and the graph normalizes them.
    """

    def specs(self, model: nn.Module, target: Path) -> list[ExportSpec]:
        """The disparity graph, named after the configured ``export.onnx_file``."""
        options = self.options()
        shape = (max(1, options["batch_size"]), options["input_channel"], options["input_height"], options["input_width"])
        if options["input_channel"] != len(self.config["mean"]):
            raise ValueError("Stereo models take RGB images: export.input_channel must be 3")
        device = self.device()
        uint8 = options["image_input"] == UINT8_PIXELS
        pixels = Normalize(PIXEL_SCALE, self.config["mean"], self.config["std"]).to(device) if uint8 else None
        make = (lambda: torch.randint(0, PIXEL_RANGE, shape, dtype=torch.uint8, device=device)) if uint8 else (
            lambda: torch.randn(*shape, device=device, dtype=next(model.parameters()).dtype))
        module = StereoExport(model, refinement_iterations(self.config, "export"), pixels)
        return [ExportSpec(module, (make(), make()), ["left_image", "right_image"], ["disparity"], target.name,
                           roles=ROLES, preprocess=tuple(self._image_preprocess(name, uint8) for name in ("left_image", "right_image")))]

    def _image_preprocess(self, name: str, in_graph: bool) -> dict[str, Any]:
        """How a raw image becomes graph input ``name`` (an ``export.json`` image step): sized to the export
        resolution beforehand, scaled and normalized in or outside the graph.
        """
        options = self.options()
        return {"kind": "image", "input": name, "height": options["input_height"], "width": options["input_width"],
                "resize": "bilinear", "antialias": False, "color": "RGB", "layout": "NCHW",
                "normalize": {"in_graph": in_graph, "scale": PIXEL_SCALE, "mean": list(self.config["mean"]),
                              "std": list(self.config["std"])}}


def main(argv=None):
    """Command line for ``export`` (KHAI's shared flow); prints the result."""
    operation_cli(PACK, "export", argv)


if __name__ == "__main__":
    main()
