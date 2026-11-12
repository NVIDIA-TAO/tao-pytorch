# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Box pseudo-labels keep boxes at the Job's confidence (needs khai_data_services's data_enhancer)."""
import unittest

from khai.op import tasks
from support import resolved

from khai_pytorch.ops.pack import ModelPack

RESOLVED = resolved()
MIN_CONFIDENCE = 0.5


class PseudoLabelTests(unittest.TestCase):
    def test_box_pseudo_labels_keep_boxes_at_the_jobs_confidence(self):
        boxes = tasks.get("detection.boxes.v1")
        prediction = {"boxes": [{"class_id": 1, "box": [0, 0, 1, 1], "score": MIN_CONFIDENCE},
                                {"class_id": 2, "box": [0, 0, 1, 1], "score": MIN_CONFIDENCE - .01}]}
        pack = ModelPack({"id": "probe", "tasks": ["detection.boxes.v1"]}, ".", {})
        pack.resolved = RESOLVED
        # the Job's auto_labeling min_confidence:
        options = pack.data_enhancer.pseudo_label_options()
        row = {"image_id": 1, "file_name": "x", "annotations": []}
        labeled = boxes.to_label(row, prediction, options)
        self.assertEqual([a["class_id"] for a in labeled["annotations"]], [1])
