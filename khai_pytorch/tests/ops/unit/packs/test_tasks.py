# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""The task registry lists the model packs installed in this environment under the task they declare."""
import unittest

from khai.op import tasks
from khai.op.loader import discover, load_manifest


class InstalledModelTests(unittest.TestCase):
    def test_every_installed_pack_is_listed_under_its_task(self):
        declared = {}
        for model, pack in discover().items():
            declared.setdefault(load_manifest(pack)["tasks"][0], []).append(model)
        self.assertEqual(set(declared) - set(tasks.TASKS), set())
        for profile in tasks.TASKS:
            with self.subTest(profile=profile):
                self.assertEqual(tasks.installed_models(profile), sorted(declared.get(profile, [])))
        self.assertEqual(tasks.installed_models("segmentation.referring.v1"), ["mask-grounding-dino"])
        self.assertEqual(tasks.installed_models("detection.boxes.v1"), [])
