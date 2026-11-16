# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""The rules package's own contracts: it exports the gear tables, its khai.harness imports stay in the
allowed runner/document modules, and importing it before the runner never cycles."""

import ast
import subprocess
import sys
from pathlib import Path

import pytest

import khai_pytorch.gear as rules

RULES_ROOT = Path(rules.__file__).parent

ALLOWED_HARNESS = (
    "khai.harness.cv.documents",
    "khai.harness.cv.errors",
    "khai.harness.cv.registries.packaged",
    "khai.harness.cv.runner.engine",
    "khai.harness.cv.runner.gears.common",
)


def test_the_package_exports_the_gear_tables():
    for name in ("GEAR", "STEPS", "PREPARE", "DEFAULTS", "register"):
        assert getattr(rules, name, None) is not None, name
    assert rules.PREPARE == {}
    assert {"fit", "search_student", "distill", "keep_pareto", "quantize", "export"} == set(rules.STEPS)


def test_the_package_imports_only_allowed_harness_modules():
    """``khai.harness`` imports stay inside the allowed runner/document modules, and the gear
    never imports the op runtime (``khai.op`` — lint-imports cannot name a subpackage of the
    external ``khai`` distribution, so this AST check covers that boundary)."""
    offenders = []
    for source in RULES_ROOT.rglob("*.py"):
        for node in ast.walk(ast.parse(source.read_text())):
            names = []
            if isinstance(node, ast.ImportFrom) and node.module:
                names = [node.module]
            elif isinstance(node, ast.Import):
                names = [a.name for a in node.names]
            for name in names:
                if name == "khai.op" or name.startswith("khai.op."):
                    offenders.append(f"{source.name}: {name}")
                elif name.startswith("khai.harness") and not any(
                        name == a or name.startswith(a + ".") for a in ALLOWED_HARNESS):
                    offenders.append(f"{source.name}: {name}")
    assert offenders == []


def test_importing_the_rules_package_first_never_cycles():
    """``import khai_pytorch.gear`` before the runner must not re-enter this package's own
    entry-point load (the gears tables build on first use, not at import)."""
    code = ("import khai_pytorch.gear\n"
            "from khai.harness.cv.runner import gears\n"
            "assert any(p.__name__ == 'khai_pytorch.gear' for p in gears.packages())\n")
    subprocess.run([sys.executable, "-c", code], check=True)
