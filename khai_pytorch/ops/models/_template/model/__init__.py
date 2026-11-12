# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""The network: architecture, checkpoint loading and saving."""
from .network import TemplateNetwork, load_network

__all__ = ["TemplateNetwork", "load_network"]
