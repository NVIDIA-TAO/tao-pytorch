# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Shared batching and device transfer for Hugging Face SigLIP2 processor outputs."""
from collections.abc import Mapping, Sequence

import torch

TensorInputs = Mapping[str, torch.Tensor]


def concatenate_inputs(samples: Sequence[TensorInputs]) -> dict[str, torch.Tensor]:
    """Join processor batches along the sample axis."""
    if not samples:
        raise ValueError("Cannot concatenate an empty batch")
    return {key: torch.cat([sample[key] for sample in samples]) for key in samples[0]}


def to_model_inputs(inputs: TensorInputs, model: torch.nn.Module) -> dict[str, torch.Tensor]:
    """Move inputs to the weights' device; cast pixels while preserving token, mask and shape dtypes."""
    weights = next(model.parameters())
    return {key: value.to(device=weights.device, dtype=weights.dtype if key == "pixel_values" else value.dtype)
            for key, value in inputs.items()}
