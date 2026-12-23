# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""No file under the package or tests/ imports another gear's package than its own."""
import ast
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
GEARS = ("khai_data_services", "khai_pytorch", "khai_deploy", "khai_automl")
OWN = "khai_pytorch"
# Nothing here imports another gear: the stacks exchange files (``khai.op.mining``, ``khai.op.embeddings``), not
# imports, and the suites stage their own fixtures.
ALLOWED = {}


def _imports(source):
    for node in ast.walk(ast.parse(source.read_text())):
        if isinstance(node, ast.Import):
            yield from (a.name for a in node.names)
        elif isinstance(node, ast.ImportFrom) and node.module:
            yield node.module


def _data_ops_imports(source):
    """The ``(module, names)`` of every ``khai_data_services`` import in ``source``."""
    found = []
    for node in ast.walk(ast.parse(source.read_text())):
        if isinstance(node, ast.ImportFrom) and node.module and (
                node.module == "khai_data_services" or node.module.startswith("khai_data_services.")):
            found.append((node.module, tuple(sorted(a.name for a in node.names))))
        elif isinstance(node, ast.Import):
            for alias in node.names:
                if alias.name == "khai_data_services" or alias.name.startswith("khai_data_services."):
                    found.append((alias.name, ()))
    return found


class CrossGearTests(unittest.TestCase):
    def test_no_source_or_test_imports_another_gear_package(self):
        offenders = []
        sources = [path for folder in ("config", "gear", "ops", "scoring", "tests")
                   for path in (ROOT / folder).rglob("*.py")]
        sources += list(ROOT.glob("*.py"))
        for source in sources:
            for name in _imports(source):
                for gear in GEARS:
                    if gear == OWN:
                        continue
                    if name == gear or name.startswith(gear + "."):
                        rel = source.relative_to(ROOT).as_posix()
                        allowed = tuple(a for prefix, names in ALLOWED.get(OWN, {}).items()
                                        if rel.startswith(prefix) for a in names)
                        if not any(name == a or name.startswith(a + ".") for a in allowed):
                            offenders.append(f"{source.relative_to(ROOT)}: {name}")
        self.assertEqual(offenders, [])

    def test_nothing_imports_the_data_gear(self):
        """Neither ``khai_pytorch`` nor its suites import a ``khai_data_services`` module: what the two stacks
        share is in ``khai.op`` and what they exchange is a file."""
        found = set()
        for source in (path for folder in ("config", "ops", "scoring", "tests") for path in (ROOT / folder).rglob("*.py")):
            rel = source.relative_to(ROOT).as_posix()
            for module, names in _data_ops_imports(source):
                found.add((rel, module, names))
        self.assertEqual(found, set())
