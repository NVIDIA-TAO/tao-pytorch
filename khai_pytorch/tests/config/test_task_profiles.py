# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""The stack's task profiles (``config/tasks/<category>/<name>.yaml``, kind
``khai/task-contract@1``): every document is a valid ``TaskProfile`` filed under its own category.
"""
import importlib
import unittest
from importlib.resources import files
from pathlib import Path

import yaml
from jsonschema import Draft202012Validator
from khai.core.cv.schema.tasks import TaskProfile
from khai.core.cv.vocab import TaskCategory

TASKS = files("khai_pytorch.config.tasks")


def task_documents():
    """Every ``<category>/<name>.yaml`` under ``config/tasks``, parsed as a ``TaskProfile``."""
    root = Path(str(TASKS))
    return {
        str(path.relative_to(root)): TaskProfile.parse(yaml.safe_load(path.read_text()))
        for path in sorted(root.glob("*/*.yaml"))
    }


class TaskProfileTests(unittest.TestCase):
    def test_every_task_profile_is_valid_and_filed_by_category(self):
        tasks = task_documents()
        self.assertTrue(tasks)
        self.assertEqual(len({profile.id for profile in tasks.values()}), len(tasks))
        for name, profile in tasks.items():
            with self.subTest(profile=name):
                self.assertEqual(profile.category, Path(name).parent.name)
                self.assertIn(profile.category, TaskCategory.values())
                Draft202012Validator.check_schema(profile.annotation.row_schema)
                Draft202012Validator.check_schema(profile.options_schema)
                self.assertEqual(len({metric.id for metric in profile.metrics}), len(profile.metrics))
                self.assertNotIn("gap_analysis", type(profile).model_fields)

    def test_the_plugin_declares_this_package(self):
        # the import stays inside the test: the config suite need not load the ops plug-in to collect
        plugin = importlib.import_module("khai_pytorch.ops.plugin").PLUGIN
        self.assertEqual(plugin.tasks_package, "khai_pytorch.config.tasks")


if __name__ == "__main__":
    unittest.main()
