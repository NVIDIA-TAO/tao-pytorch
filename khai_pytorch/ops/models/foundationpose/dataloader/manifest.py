# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Generate a KHAI JSONL file with one row per posed BOP instance."""
import argparse
import json
import os
import tempfile
from pathlib import Path

from khai_pytorch.ops.models.foundationpose.dataloader.dataset import iter_rows


def main():
    """Write the selected BOP scenes to a JSONL instance manifest."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", required=True, type=Path)
    parser.add_argument("--split", required=True)
    parser.add_argument("--models-dir", default="models")
    parser.add_argument("--scene", type=int, action="append", help="Scene ID, repeat to select multiple")
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile("w", dir=args.output.parent, delete=False, encoding="utf-8") as stream:
        tmp = Path(stream.name)
        try:
            count = 0
            for row in iter_rows(args.root, args.split, args.models_dir, args.scene):
                stream.write(json.dumps(row) + "\n")
                count += 1
            if not count:
                raise ValueError("No usable BOP instances found")
            stream.close()
            os.replace(tmp, args.output)
        finally:
            tmp.unlink(missing_ok=True)
    print(f"Wrote {count} instances to {args.output}")


if __name__ == "__main__":
    main()
