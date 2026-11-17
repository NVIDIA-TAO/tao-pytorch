# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""The ops package never imports the harness, where the model gear's rules now live
(``khai.harness.cv.runner.gears.model_gear``; the old ``khai_pytorch.gear`` stays forbidden).
lint-imports cannot name ``khai.harness`` — a subpackage of the external ``khai`` distribution — so
this AST check covers that boundary."""
import ast
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
FORBIDDEN = ("khai_pytorch.gear", "khai.harness")


def _imports(source):
    for node in ast.walk(ast.parse(source.read_text())):
        if isinstance(node, ast.Import):
            yield from (a.name for a in node.names)
        elif isinstance(node, ast.ImportFrom) and node.module:
            yield node.module


def test_ops_never_imports_the_gear_or_the_harness():
    offenders = []
    for source in (ROOT / "ops").rglob("*.py"):
        for name in _imports(source):
            for forbidden in FORBIDDEN:
                if name == forbidden or name.startswith(forbidden + "."):
                    offenders.append(f"{source.relative_to(ROOT)}: {name}")
    assert offenders == []
