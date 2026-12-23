# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""In-training retrieval keeps gallery/query roles and PAS relevance independent of paired training."""

from copy import deepcopy

import pytest
import torch
from khai_pytorch.ops.models.siglip2.dataloader.experiments import PairDataset
from khai_pytorch.ops.models.siglip2.scripts import retrieval


@pytest.mark.parametrize("batch_size", [1, 3])
def test_validation_scores_captionless_gallery_against_only_declared_queries(tmp_path, monkeypatch, batch_size):
    gallery = [
        {"file_name": "g0.jpg", "role": "gallery", "image_attr_values": [1], "image_accessory_ids": [5]},
        {"file_name": "g1.jpg", "role": "gallery", "image_attr_values": [1], "image_accessory_ids": []},
        {"file_name": "g2.jpg", "role": "gallery", "image_attr_values": [4], "image_accessory_ids": [5]},
    ]
    queries = [
        {"file_name": "not-in-gallery.jpg", "role": "query", "caption": "accessory",
         "text_attr_values": [1], "text_accessory_ids": [5]},
        {"role": "query", "text": "other", "text_attr_values": [4], "text_accessory_ids": []},
    ]
    rows = gallery + queries
    original = deepcopy(rows)
    encoded = []

    def encode(pack, dataset, options):
        encoded.append(dataset.rows)
        if "text" in dataset.rows[0]:
            return torch.eye(2)
        return torch.tensor([[0.8, 0.6], [1.0, 0.0], [0.0, 1.0]])

    monkeypatch.setattr(retrieval, "encode_rows", encode)
    metrics = retrieval.evaluate_pairs(
        None, PairDataset(rows, tmp_path),
        {"text_file": None, "batch_size": batch_size, "pas_ground_truth_mode": "scalar_plus_accessories"},
    )

    assert encoded == [
        [{"file_name": row["file_name"]} for row in gallery],
        [{"text": "accessory"}, {"text": "other"}],
    ]
    assert metrics == {"val/pas/overall_mAP": 0.75, "val/pas/overall_R@1": 0.5, "val/pas/overall_R@5": 1.0,
                       "val/pas/overall_R@10": 1.0}
    assert rows == original


def test_paired_validation_still_uses_all_captions_and_unique_images(tmp_path, monkeypatch):
    rows = [
        {"file_name": "red.jpg", "caption": "red"},
        {"file_name": "red.jpg", "caption": "red again"},
        {"file_name": "blue.jpg", "caption": "blue", "role": "both"},
    ]
    encoded = []

    def encode(pack, dataset, options):
        encoded.append(dataset.rows)
        return torch.tensor([[1.0, 0.0], [1.0, 0.0], [0.0, 1.0]]) if "text" in dataset.rows[0] else torch.eye(2)

    monkeypatch.setattr(retrieval, "encode_rows", encode)
    metrics = retrieval.evaluate_pairs(
        None, PairDataset(rows, tmp_path), {"text_file": None, "batch_size": 2, "pas_ground_truth_mode": "paired_caption"},
    )
    assert encoded[0] == [{"file_name": "red.jpg"}, {"file_name": "blue.jpg"}]
    assert encoded[1] == [{"text": row["caption"]} for row in rows]
    assert metrics["val/pas/overall_mAP"] == 1.0


@pytest.mark.parametrize("rows", [
    [{"file_name": "g.jpg", "role": "gallery"}],
    [{"role": "query", "text": "query"}],
    [{"file_name": "g.jpg", "role": "unknown", "caption": "query"}],
    [{"file_name": "g.jpg", "role": "gallery"}, {"role": "query", "caption": ""}],
])
def test_incomplete_or_invalid_role_sets_are_refused(tmp_path, rows):
    with pytest.raises(ValueError, match="gallery|query|role"):
        retrieval.evaluate_pairs(
            None, PairDataset(rows, tmp_path),
            {"text_file": None, "batch_size": 2, "pas_ground_truth_mode": "paired_caption"},
        )
