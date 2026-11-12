# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Download DINOv3 weights for this pack and print the KHAI checkpoint and config.

The default source is timm's copy of Meta's release (``timm/<timm architecture>.lvd1689m``, DINOv3 License, not gated).
``--source huggingface`` takes the gated ``facebook/dinov3-*`` transformers export instead; it needs your own
``hf auth login`` after accepting the license, and is converted to timm layout when loaded.

    python -m khai_pytorch.ops.models.dinov3.scripts.setup --arch vit_b --output .khai/models/dinov3-vitb16
"""
import argparse
import json
from pathlib import Path

from huggingface_hub import snapshot_download

from khai_pytorch.ops.models.dinov3.model import VARIANTS

HF_REPOS = {"vit_s": "facebook/dinov3-vits16-pretrain-lvd1689m", "vit_s_plus": "facebook/dinov3-vits16plus-pretrain-lvd1689m",
            "vit_b": "facebook/dinov3-vitb16-pretrain-lvd1689m", "vit_l": "facebook/dinov3-vitl16-pretrain-lvd1689m",
            "vit_h_plus": "facebook/dinov3-vith16plus-pretrain-lvd1689m", "vit_7b": "facebook/dinov3-vit7b16-pretrain-lvd1689m"}


def main(argv=None):
    """Download the ``--arch`` weights from ``--source`` into ``--output``; print the KHAI checkpoint and config."""
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--arch", default="vit_b", choices=sorted(VARIANTS))
    parser.add_argument("--source", default="timm", choices=["timm", "huggingface"])
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args(argv)
    repo = f"timm/{VARIANTS[args.arch]}.lvd1689m" if args.source == "timm" else HF_REPOS[args.arch]
    path = Path(snapshot_download(repo, local_dir=args.output, allow_patterns=["*.json", "*.md", "model.safetensors"]))
    print(json.dumps({"checkpoint": str(path / "model.safetensors"), "config": {"model": {"arch": args.arch}}}, indent=2))


if __name__ == "__main__":
    main()
