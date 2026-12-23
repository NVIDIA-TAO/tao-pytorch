# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""No silently swallowed errors outside the test suites.

A broad ``except`` (``Exception``/``BaseException``/bare ``except``) may only stay broad when what it
catches is genuinely unknown — and then the failure must be visible: re-raised (typed or not),
recorded into result/state, or logged with context. This check fails on (a) a bare ``except:``,
(b) a broad handler whose body is only ``pass``/``continue``/``break``/``return``/``...`` and
(c) a broad handler that neither raises, records (an assignment or a state/result call), nor logs,
unless its ``except`` line carries ``# best-effort: <reason>``.
"""

import ast
import re
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]

_BROAD = {"Exception", "BaseException"}
_VISIBLE = {
    # logging and reporting
    "debug", "info", "warning", "warn", "_warn", "error", "exception", "critical", "fatal", "log",
    "print", "record", "report", "emit", "problem", "set_exception", "fail",
    # recording into stores, queues and state objects
    "save", "store", "put", "append", "add", "extend", "update", "set", "insert", "write",
    "mark", "uncertain_submission", "reject_submission", "accept_submission",
}
_BEST_EFFORT = re.compile(r"#\s*best-effort:", re.IGNORECASE)


def _broad_catch(handler: ast.ExceptHandler) -> bool:
    if handler.type is None:
        return True
    nodes = handler.type.elts if isinstance(handler.type, ast.Tuple) else [handler.type]
    return any(isinstance(node, ast.Name) and node.id in _BROAD for node in nodes)


def _trivial_return(statement: ast.stmt) -> bool:
    """``return`` or ``return <constant>``: swallows the failure into a default answer."""
    return isinstance(statement, ast.Return) and (
        statement.value is None or isinstance(statement.value, ast.Constant))


def _empty_only(handler: ast.ExceptHandler) -> bool:
    """The body is only ``pass``, ``continue``, ``break``, a trivial ``return`` or ``...``."""
    for statement in handler.body:
        if isinstance(statement, (ast.Pass, ast.Continue, ast.Break)) or _trivial_return(statement):
            continue
        if (isinstance(statement, ast.Expr) and isinstance(statement.value, ast.Constant)
                and statement.value.value is Ellipsis):
            continue
        return False
    return True


def _call_name(node: ast.Call) -> str:
    func = node.func
    if isinstance(func, ast.Attribute):
        return func.attr
    if isinstance(func, ast.Name):
        return func.id
    return ""


def _visible(handler: ast.ExceptHandler) -> bool:
    """The handler raises, records (assignment, a computed result, a state call) or logs."""
    for node in ast.walk(ast.Module(body=handler.body, type_ignores=[])):
        if isinstance(node, (ast.Raise, ast.Assign, ast.AnnAssign, ast.AugAssign, ast.Delete)):
            return True
        if (isinstance(node, ast.Return) and node.value is not None
                and not isinstance(node.value, ast.Constant)):
            return True  # a computed result carries the failure to the caller
        if isinstance(node, ast.Call) and _call_name(node) in _VISIBLE:
            return True
    return False


def _problems(directory: Path) -> list[str]:
    problems = []
    for path in sorted(directory.rglob("*.py")):
        parts = path.relative_to(directory).parts
        if "tests" in parts or any(part.startswith(".") for part in parts) \
                or any(part in {"dist", "__pycache__", "docs", "docker"} for part in parts):
            continue
        text = path.read_text(encoding="utf-8")
        lines = text.splitlines()
        tree = ast.parse(text, filename=str(path))
        for node in ast.walk(tree):
            if not isinstance(node, ast.ExceptHandler):
                continue
            if node.type is None:
                problems.append(f"{path}:{node.lineno} bare `except:`")
                continue
            if not _broad_catch(node):
                continue
            comment = _BEST_EFFORT.search(lines[node.lineno - 1])
            if _empty_only(node):
                problems.append(f"{path}:{node.lineno} broad handler only passes/returns")
            elif not _visible(node) and comment is None:
                problems.append(f"{path}:{node.lineno} broad handler neither raises, records nor logs")
        for node in ast.walk(tree):
            if not isinstance(node, ast.Call):
                continue
            func = node.func
            name = func.attr if isinstance(func, ast.Attribute) else getattr(func, "id", "")
            if name != "suppress":
                continue
            broad = not node.args or any(
                isinstance(arg, ast.Name) and arg.id in _BROAD for arg in node.args)
            if broad:
                problems.append(f"{path}:{node.lineno} contextlib.suppress swallows a broad failure")
    return problems


class NoSilentExceptTests(unittest.TestCase):
    def test_no_silently_swallowed_errors(self):
        self.assertEqual(_problems(ROOT), [])


if __name__ == "__main__":
    unittest.main()
