# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""No document of this repository names a ``khai.``/``khai_`` module path that does not resolve.

Scanned: every ``pyproject.toml``, ``AGENTS.md``, ``README*`` and ``docs/**/*.md`` (build trees,
venvs and dot-folders skipped). A reference is a dotted path ``khai.a.b[.c][:attr]`` or
``khai_a.b[.c][:attr]``; it resolves when its longest module prefix has an import spec
(``importlib.util.find_spec``) and every remaining segment, and a ``:attr``, is an attribute.
Deliberate mentions of moved or historical names live in ``dangling_khai_refs.allowlist``.
"""

import importlib
import importlib.util
import re
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]  # the repository root
ALLOWLIST = Path(__file__).with_name("dangling_khai_refs.allowlist")
# A ``khai``/``khai_*`` dotted path: backticked, in a description or a prose mention.
SCHEMA_ID = re.compile(r"\.v[0-9]+$")   # a document schema id (khai.export.v1), not a module path
TOKEN = re.compile(r"khai(?:_[A-Za-z0-9_]+|\.[A-Za-z0-9_]+)(?:[.:][A-Za-z0-9_]+)*")
# A token ending in one of these names a file or object kind (``khai_cv_tool.py``, ``khai.db``),
# not a module path.
FILE_EXTENSIONS = frozenset(
    {
        "bin", "cfg", "csv", "db", "engine", "exe", "git", "gz", "html", "ini", "jpg", "json",
        "jsonl", "lock", "log", "md", "npy", "npz", "onnx", "parquet", "pb", "pkl", "png", "pt",
        "pth", "py", "rst", "sandbox", "sh", "so", "sqsh", "tar", "toml", "ts", "txt", "uff",
        "venv", "whl", "yaml", "yml", "zip",
    }
)
SKIP_DIRS = frozenset(
    {"build", "dist", "node_modules", "__pycache__", "venv", ".venv", ".mypy_cache"}
)


def scanned_files() -> list[Path]:
    """Every ``pyproject.toml``, ``AGENTS.md``, ``README*`` and ``docs/**/*.md`` of the repository."""
    found = []
    for path in sorted(ROOT.rglob("*")):
        if not path.is_file() or any(
            part.startswith(".") or part in SKIP_DIRS for part in path.parts
        ):
            continue
        if (
            path.name in ("pyproject.toml", "AGENTS.md")
            or path.name.startswith("README")
            or (path.suffix == ".md" and "docs" in path.parts)
        ):
            found.append(path)
    return found


def references(path: Path) -> list[str]:
    """The distinct ``khai.``/``khai_`` module paths ``path`` names: at least two segments, not
    ending in a file extension, not a versioned schema id and not the head of a hyphenated id
    (``khai.code-bundle.v1``: a module path has no hyphen)."""
    text = path.read_text(encoding="utf-8", errors="replace")
    refs = []
    tokens = {match.group(0) for match in TOKEN.finditer(text) if text[match.end():match.end() + 1] != "-"}
    for token in tokens:
        segments = token.partition(":")[0].split(".")
        if len(segments) >= 2 and segments[-1].lower() not in FILE_EXTENSIONS and not SCHEMA_ID.search(token):
            refs.append(token)
    return refs


def resolvable(reference: str) -> bool:
    """``reference`` resolves: its longest module prefix has an import spec and each segment left
    over (and a ``:attr``) is an attribute. A module whose import raises (an optional dependency
    may be absent) counts by its spec alone."""
    module, _, attribute = reference.partition(":")
    segments, tail = module.split("."), []
    while segments:
        try:
            found = importlib.util.find_spec(".".join(segments))
        except (ImportError, AttributeError, ValueError):
            found = None
        if found is not None:
            break
        tail.insert(0, segments.pop())
    if not segments:
        return False
    names = tail + ([attribute] if attribute else [])
    if not names:
        return True
    try:
        value = importlib.import_module(".".join(segments))
    except Exception:  # noqa: BLE001 -- an optional dependency may be absent; the spec resolved
        return True
    for name in names:
        if not hasattr(value, name):
            return False
        value = getattr(value, name)
    return True


class DanglingReferenceTests(unittest.TestCase):
    def test_every_khai_module_path_a_document_names_resolves(self):
        allowlist = {
            line.strip()
            for line in ALLOWLIST.read_text().splitlines()
            if line.strip() and not line.startswith("#")
        }
        dangling = sorted(
            {
                f"{path.relative_to(ROOT)}: {reference}"
                for path in scanned_files()
                for reference in references(path)
                if reference not in allowlist and not resolvable(reference)
            }
        )
        self.assertEqual(
            dangling,
            [],
            "documents name khai module paths that do not resolve; fix the text or list a"
            " deliberate historical mention in dangling_khai_refs.allowlist:\n"
            + "\n".join(dangling),
        )


if __name__ == "__main__":
    unittest.main()
