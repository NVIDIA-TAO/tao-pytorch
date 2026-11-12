# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""TODO: define the network and build it from the configuration.

Keep upstream code (backbones, heads, losses) in this folder, grouped by role in
subfolders when there are many files (e.g. backbone/, head/, loss/).
"""
import torch


class TemplateNetwork(torch.nn.Module):
    """Placeholder with one parameter so training, saving and loading run end to end."""

    def __init__(self, config):
        super().__init__()
        self.score = torch.nn.Parameter(torch.zeros(1))  # TODO: real layers.

    def forward(self, inputs):
        """Return the placeholder score, whatever the ``inputs``."""
        return self.score


def load_network(checkpoint, config, device):
    """Strict loading: a complete state dict for this exact architecture."""
    network = TemplateNetwork(config)
    network.load_state_dict(torch.load(checkpoint, map_location="cpu", weights_only=True), strict=True)
    return network.to(device).eval()
