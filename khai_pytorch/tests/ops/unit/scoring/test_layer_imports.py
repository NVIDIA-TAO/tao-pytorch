# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""The scorer layer's boundary (DESIGN §7e): every module under ``khai_pytorch/scoring`` imports
only the standard library, numpy, jsonschema, its own package and ``khai.op.api`` — the scorers
reach khai.op through its published API alone, so the task code stays the model gear's without a
khai.op internals dependency.
"""
import ast
import unittest
from pathlib import Path
from sys import stdlib_module_names

from khai.op import plugins, tasks
from khai_pytorch.scoring import SCORERS

SCORING = Path(__file__).parents[4] / "scoring"
ALLOWED = ("khai.op.api", "khai_pytorch.scoring", "numpy", "jsonschema")
_STDLIB = set(stdlib_module_names)


def _imports(path: Path) -> set[str]:
    """Every module ``path`` imports from, as dotted roots."""
    found = set()
    for node in ast.walk(ast.parse(path.read_text())):
        if isinstance(node, ast.Import):
            found.update(alias.name for alias in node.names)
        elif isinstance(node, ast.ImportFrom) and node.module:
            found.add(node.module)
    return found


class ScoringLayerTests(unittest.TestCase):
    def test_scoring_modules_import_only_their_allowed_roots(self):
        checked = []
        for path in sorted(SCORING.rglob("*.py")):
            with self.subTest(module=path.relative_to(SCORING)):
                checked.append(path)
                for name in _imports(path):
                    allowed = name.partition(".")[0] in _STDLIB or any(
                        name == root or name.startswith(root + ".") for root in ALLOWED
                    )
                    self.assertTrue(allowed, f"{path.name} imports {name}, which a scorer may not import")
        self.assertGreaterEqual(len(checked), 10, "expected the ten task scorers under scoring/")

    def test_every_task_profile_has_a_registered_scorer(self):
        self.assertEqual(set(SCORERS), set(tasks.TASKS))
        self.assertEqual(set(plugins.registries().scorers), set(tasks.TASKS))
        for profile, scorer_cls in SCORERS.items():
            with self.subTest(profile=profile):
                self.assertIs(plugins.registries().scorers[profile], scorer_cls)


if __name__ == "__main__":
    unittest.main()
