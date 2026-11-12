# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""No file under the package or tests/ imports another gear's package than its own."""
import ast
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
GEARS = ("khai_data_services", "khai_pytorch", "khai_deploy", "khai_automl")
OWN = "khai_pytorch"
ALLOWED = {"khai_pytorch": {"ops": ("khai_data_services.ops",), "tests/ops": ("khai_data_services.ops",)}}

# Every ``khai_data_services.ops`` import line under ``khai_pytorch/ops`` today, as
# ``(file, module, names)``: the ops may use the data gear's ops and nothing else of ``khai_data_services``,
# and these exact lines are pinned so the contract cannot grow silently (S1 R5).
DATA_OPS_IMPORTS = {
    ("ops/pack.py", "khai_data_services.ops.components.data_enhancer", ("DataEnhancer",)),
    ("ops/models/_template/scripts/enhance.py", "khai_data_services.ops.components.data_enhancer",
     ("DataEnhancer",)),
    ("ops/models/oneformer/scripts/enhance.py", "khai_data_services.ops.components.data_enhancer",
     ("DataEnhancer",)),
    ("ops/models/segformer/scripts/enhance.py", "khai_data_services.ops.components.data_enhancer",
     ("DataEnhancer",)),
    ("ops/models/siglip2/utils/mining_scoring.py", "khai_data_services.ops.methods.mining.uncertainty",
     ("PredictionGroup", "score_predictions")),
    ("ops/models/siglip2/utils/mining_scoring.py", "khai_data_services.ops.methods.mining.utils",
     ("unit_rows",)),
    ("ops/models/siglip2/scripts/mining.py", "khai_data_services.ops.methods.mining.base",
     ("MiningBatch", "MiningSample")),
    ("ops/models/siglip2/scripts/mining.py", "khai_data_services.ops.methods.mining.utils",
     ("eligible_ids",)),
    ("ops/models/siglip2/scripts/mining.py", "khai_data_services.ops.methods.mining.hybrid",
     ("HybridMining",)),
    ("ops/models/siglip2/scripts/enhance.py", "khai_data_services.ops.components.data_enhancer",
     ("DataEnhancer",)),
    ("ops/models/siglip2/scripts/enhance.py", "khai_data_services.ops.components.data_enhancer",
     ("MiningRequest",)),
    ("ops/models/mask_grounding_dino/scripts/enhance.py", "khai_data_services.ops.components.data_enhancer",
     ("DataEnhancer",)),
    ("ops/models/dinov3/scripts/enhance.py", "khai_data_services.ops.components.data_enhancer",
     ("DataEnhancer",)),
}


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
        sources = [path for folder in ("config", "gear", "ops", "tests")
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

    def test_the_khai_data_ops_imports_are_the_pinned_list(self):
        """``khai_pytorch.ops`` may import ``khai_data_services.ops`` and nothing else of ``khai_data_services``; the
        exact import lines it uses today are pinned so the contract cannot grow silently."""
        found = set()
        for source in (ROOT / "ops").rglob("*.py"):
            rel = source.relative_to(ROOT).as_posix()
            for module, names in _data_ops_imports(source):
                self.assertTrue(module.startswith("khai_data_services.ops"), f"{rel}: {module}")
                found.add((rel, module, names))
        self.assertEqual(found, DATA_OPS_IMPORTS)
