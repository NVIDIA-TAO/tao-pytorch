# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Shared processor batching preserves sample order and integer input dtypes."""
import pytest
import torch

from khai_pytorch.ops.models.siglip2.utils.tensors import concatenate_inputs, to_model_inputs


def test_transfer_casts_pixels_and_keeps_integer_metadata():
    model = torch.nn.Linear(2, 2).to(dtype=torch.float64)
    inputs = {"pixel_values": torch.tensor([[0.25, 0.5]]),
              "input_ids": torch.tensor([[3, 7]], dtype=torch.long),
              "pixel_attention_mask": torch.tensor([[1, 0]], dtype=torch.int32),
              "spatial_shapes": torch.tensor([[1, 2]], dtype=torch.long)}
    actual = to_model_inputs(inputs, model)
    assert actual["pixel_values"].dtype == torch.float64
    assert inputs["pixel_values"].dtype == torch.float32
    for name in ("input_ids", "pixel_attention_mask", "spatial_shapes"):
        torch.testing.assert_close(actual[name], inputs[name])


def test_batching_keeps_image_and_metadata_order():
    samples = [{"pixel_values": torch.full((1, 3, 2), value),
                "spatial_shapes": torch.tensor([[value, 2]], dtype=torch.long)} for value in (1.0, 3.0)]
    batch = concatenate_inputs(samples)
    assert batch["pixel_values"].shape == (2, 3, 2)
    assert batch["pixel_values"][:, 0, 0].tolist() == [1.0, 3.0]
    assert batch["spatial_shapes"].tolist() == [[1, 2], [3, 2]]
    with pytest.raises(ValueError, match="empty"):
        concatenate_inputs([])
