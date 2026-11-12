# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""``khai_pytorch.config`` imports only ``khai.core``, the standard library and pydantic/yaml."""

import ast
import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
CONFIG = ROOT / "config"
ALLOWED = {"khai.core", "khai_pytorch.config", "pydantic", "pydantic_core", "yaml"}


def _imported_names(source):
    """Every module name a Python source file imports, top-level only."""
    for node in ast.walk(ast.parse(source.read_text())):
        if isinstance(node, ast.Import):
            yield from (alias.name for alias in node.names)
        elif isinstance(node, ast.ImportFrom) and node.module:
            yield node.module


class ConfigImportBoundaryTests(unittest.TestCase):
    def test_config_imports_only_the_shared_contract_and_plain_libraries(self):
        """No file under ``khai_pytorch/config`` imports the ops, the rules, the runtime,
        another gear or a heavy library: the configuration is read by every side."""
        offenders = []
        for source in sorted(CONFIG.rglob("*.py")):
            for name in _imported_names(source):
                top = name.split(".")[0]
                if top in sys.stdlib_module_names or name in ALLOWED or any(
                    name == allowed or name.startswith(allowed + ".") for allowed in ALLOWED
                ):
                    continue
                offenders.append(f"{source.relative_to(ROOT)}: {name}")
        self.assertEqual(offenders, [])


if __name__ == "__main__":
    unittest.main()
