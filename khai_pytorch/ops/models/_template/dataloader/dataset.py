# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""TODO: the model's data pipeline (image loading, resizing, normalization, target encoding).

Rows follow the pack's ``data_format`` (``mgd.referring``: ``file_name``, ``image_id``,
``grounding.expression`` and RLE ``grounding.regions``).
"""
from khai_pytorch.ops.components.data_module import DataModule
class TemplateDataModule(DataModule):
    """Placeholder data pipeline: passes the image path and the row through unchanged."""

    def load_sample(self, row, image_root):
        """Inference inputs for one row; for now the image path and the row itself."""
        # TODO: load and transform the image (self.image_path(row, image_root)). Inference must not need annotations.
        return {"image": self.image_path(row, image_root), "row": row}

    def load_training_sample(self, row, image_root):
        """The inference inputs plus the row's RLE ``grounding.regions`` as the target."""
        # TODO: the inference inputs plus targets built from row["grounding"]["regions"].
        return {**self.load_sample(row, image_root), "regions": row["grounding"]["regions"]}
