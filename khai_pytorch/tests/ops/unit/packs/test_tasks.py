# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""The task registry's catalog completeness, including the model packs installed in this environment."""
import unittest

from khai.op import tasks
from support import ProbePack

EXPECTED = {"segmentation": ["segmentation.semantic.v1", "segmentation.referring.v1",
                             "segmentation.instance.v1", "segmentation.panoptic.v1"],
            "detection": ["detection.boxes.v1", "detection.grounding.v1"],
            "depth": ["depth.metric.v1", "depth.relative.v1", "depth.stereo.v1"],
            "embedding": ["embedding.retrieval.v1"]}


def analyzer(profile, config=None):
    """The task's registered analyzer, attached to a bare pack of that task."""
    pack = ProbePack({"id": "probe", "tasks": [profile]}, ".", config or {})
    return pack.gap_analyzer


class RegistryTests(unittest.TestCase):
    def test_every_profile_is_registered_with_a_complete_entry(self):
        for category, ids in EXPECTED.items():
            self.assertEqual(tasks.profiles(category), ids)
        catalog = tasks.catalog()
        self.assertEqual(set(catalog), {"Segmentation", "Detection", "Depth", "Embedding / retrieval"})
        entries = {entry["id"]: entry for group in catalog.values() for entry in group}
        self.assertEqual(set(entries), set(tasks.TASKS))
        for profile, entry in entries.items():
            with self.subTest(profile=profile):
                directions = all(m["direction"] in ("maximize", "minimize") for m in entry["metrics"])
                self.assertTrue(directions)
                self.assertTrue(entry["protocol"].startswith("khai-") and entry["reference_models"])
                task = tasks.get(profile)
                analyzer_cls = task.gap_analyzer
                base = next((c for c in analyzer_cls.__mro__ if c.__name__ == "GapAnalyzer"), None)
                is_analyzer = base is not None and analyzer_cls is not base
                self.assertTrue(is_analyzer)
                self.assertTrue(entry["gap_analyzer"]["failure_kinds"])
                self.assertIsInstance(analyzer(profile), analyzer_cls)
        referring = tasks.describe("segmentation.referring.v1")
        self.assertEqual(referring, entries["segmentation.referring.v1"])
        installed = entries["segmentation.referring.v1"]["models"]["installed"]
        self.assertEqual(installed, ["mask-grounding-dino"])
        self.assertEqual(tasks.installed_models("detection.boxes.v1"), [])
        with self.assertRaisesRegex(ValueError, "No task profile"):
            tasks.get("segmentation.unknown.v1")
