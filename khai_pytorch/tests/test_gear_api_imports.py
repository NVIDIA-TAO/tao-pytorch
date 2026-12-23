# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""This gear imports khai only through its declared, semver'd surface: ``khai.op.api`` (the worker
SDK) and ``khai.core.cv.api`` (the shared contracts). Any other ``khai.op`` or ``khai.core`` module
is an internal a minor khai release may change; a name the gear needs is added to the API instead."""

import ast
from pathlib import Path

PACKAGE = Path(__file__).resolve().parents[1]
API = {"khai.op.api", "khai.core.cv.api"}
SKIPPED = {"tests", "build", "dist", "__pycache__", ".venv", ".venv-ops"}


def _internal_imports(path: Path) -> list[str]:
    tree = ast.parse(path.read_text())
    found = []
    for node in ast.walk(tree):
        names = [alias.name for alias in node.names] if isinstance(node, ast.Import) else (
            [node.module] if isinstance(node, ast.ImportFrom) and node.module and not node.level else [])
        found += [name for name in names if name.startswith(("khai.op", "khai.core")) and name not in API]
    return found


def test_the_gear_imports_khai_only_through_its_api():
    offenders = [
        f"{path.relative_to(PACKAGE)}: {name}"
        for path in sorted(PACKAGE.rglob("*.py"))
        if not SKIPPED & set(path.relative_to(PACKAGE).parts)
        for name in _internal_imports(path)
    ]
    assert offenders == []


def test_the_api_names_resolve():
    import khai.core.cv.api as core_api  # noqa: PLC0415 - the check reads the installed API
    import khai.op.api as op_api  # noqa: PLC0415

    for api in (op_api, core_api):
        for name in api.__all__:
            assert getattr(api, name) is not None, f"{api.__name__}.{name}"
