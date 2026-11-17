# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Download a SigLIP2 release for this pack: a local snapshot plus the weights file used as the KHAI checkpoint.

Usage:
    python -m khai_pytorch.ops.models.siglip2.scripts.setup --version siglip2-base-patch16-224 --output .khai/models/siglip2-base-patch16-224
"""
import argparse
import json
from collections.abc import Sequence
from pathlib import Path

from huggingface_hub import snapshot_download
from khai.core.cv.config import load_model
from khai_pytorch.config.models.siglip2.model import SIGLIP2_VARIANTS

from khai_pytorch.ops.models.siglip2.utils.snapshot import release


def main(argv: Sequence[str] | None = None) -> None:
    """Download the ``--version`` snapshot to ``--output``; print the KHAI checkpoint (its weights file) and config.
    The default version is the recipe's of siglip2-pas, khai's built-in SigLIP2 model (siglip2 itself is not enabled)."""
    configuration = load_model("siglip2-pas")
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--version", default=configuration["model"]["variant"],
                        choices=sorted(variant.id for variant in SIGLIP2_VARIANTS))
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args(argv)
    path = Path(snapshot_download(release(args.version).hf_repo, local_dir=args.output))
    weights = next(p for p in (path / "model.safetensors", path / "pytorch_model.bin") if p.is_file())
    model = {"variant": args.version, "snapshot": str(path)}
    architecture = json.loads((path / "config.json").read_text())
    image_size = architecture["vision_config"].get("image_size")
    if image_size is not None:
        model["image_size"] = image_size
    print(json.dumps({"checkpoint": str(weights), "config": {"model": model}}, indent=2))


if __name__ == "__main__":
    main()
