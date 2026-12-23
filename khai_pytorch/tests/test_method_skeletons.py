# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Every registered method skeleton declares it.

A method class whose ``run`` unconditionally raises ``not_implemented`` sets ``built = False``:
describe reports it and the host routes no Job to it. A ``built = False`` class's ``run`` is that
refusal — never a stub that succeeds.
"""

import ast
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
METHODS = ROOT / "ops" / "methods"


def _registered_classes(tree):
    """The classes a ``@register(...)`` decorator marks as methods."""
    for node in ast.walk(tree):
        if not isinstance(node, ast.ClassDef):
            continue
        for decorator in node.decorator_list:
            func = decorator.func if isinstance(decorator, ast.Call) else decorator
            if isinstance(func, ast.Name) and func.id == "register":
                yield node
                break
            if isinstance(func, ast.Attribute) and func.attr == "register":
                yield node
                break


def _declared_unbuilt(cls):
    """``built = False`` in the class body."""
    for statement in cls.body:
        if (isinstance(statement, ast.Assign) and isinstance(statement.value, ast.Constant)
                and statement.value.value is False
                and any(isinstance(target, ast.Name) and target.id == "built" for target in statement.targets)):
            return True
        if (isinstance(statement, ast.AnnAssign) and isinstance(statement.target, ast.Name)
                and statement.target.id == "built" and isinstance(statement.value, ast.Constant)
                and statement.value.value is False):
            return True
    return False


def _run_refuses_not_implemented(cls):
    """The class's own ``run`` is a docstring and a single ``not_implemented`` raise."""
    run = next((node for node in cls.body if isinstance(node, ast.FunctionDef) and node.name == "run"), None)
    if run is None:
        return False
    statements = list(run.body)
    if statements and isinstance(statements[0], ast.Expr) and isinstance(statements[0].value, ast.Constant):
        statements = statements[1:]  # the docstring
    if len(statements) != 1 or not isinstance(statements[0], ast.Raise):
        return False
    raised = ast.unparse(statements[0])
    return "NOT_IMPLEMENTED" in raised or "NotImplementedError" in raised


class MethodSkeletonTests(unittest.TestCase):
    def test_every_skeleton_declares_built_false(self):
        problems = []
        for path in sorted(METHODS.rglob("*.py")):
            tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
            for cls in _registered_classes(tree):
                refused, unbuilt = _run_refuses_not_implemented(cls), _declared_unbuilt(cls)
                if refused and not unbuilt:
                    problems.append(f"{path}:{cls.lineno} {cls.name} refuses not_implemented without built = False")
                if unbuilt and not refused:
                    problems.append(f"{path}:{cls.lineno} {cls.name} is built = False but its run does not refuse")
        self.assertEqual(problems, [])


if __name__ == "__main__":
    unittest.main()
