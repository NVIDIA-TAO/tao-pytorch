# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""No source file of this repository names ``khai.export.v2`` or ``khai/model-export@2``.

The export metadata keeps version 1 on the first release line: the released batch-size form
upgrades through ``read_export`` inside the same ``khai.export.v1`` / ``khai/model-export@1`` ids,
so no document, kind, schema id or prose may carry the unreleased v2/@2 ids.
"""

import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]  # the repository root
BANNED = ("khai.export.v2", "khai/model-export@2")
# Text-bearing file types a versioned id could travel in; binary artifacts are skipped.
TEXT_SUFFIXES = frozenset(
    {
        ".allowlist", ".cfg", ".csv", ".ini", ".j2", ".jinja", ".json", ".jsonl", ".lock",
        ".md", ".py", ".rst", ".sh", ".sql", ".svg", ".toml", ".txt", ".xml", ".yaml", ".yml",
    }
)
SKIP_DIRS = frozenset(
    {"build", "dist", "node_modules", "__pycache__", "venv", ".mypy_cache", ".tox"}
)
SELF = Path(__file__).resolve()


def scanned_files() -> list[Path]:
    """Every text-source file of the repository (build trees, venvs and dot-folders skipped)."""
    found = []
    for path in sorted(ROOT.rglob("*")):
        if not path.is_file() or path == SELF:
            continue
        relative = path.relative_to(ROOT).parts
        if any(part.startswith(".") or part in SKIP_DIRS for part in relative):
            continue
        if path.suffix.lower() in TEXT_SUFFIXES or "." not in path.name:
            found.append(path)
    return found


class NoExportV2Tests(unittest.TestCase):
    def test_no_source_file_names_the_unreleased_export_ids(self):
        hits = sorted(
            f"{path.relative_to(ROOT)}: {banned}"
            for path in scanned_files()
            for banned in BANNED
            if banned in path.read_text(encoding="utf-8", errors="replace")
        )
        self.assertEqual(
            hits,
            [],
            "the export keeps version 1 (khai.export.v1, khai/model-export@1); no file may name"
            " the unreleased ids:\n" + "\n".join(hits),
        )


if __name__ == "__main__":
    unittest.main()
