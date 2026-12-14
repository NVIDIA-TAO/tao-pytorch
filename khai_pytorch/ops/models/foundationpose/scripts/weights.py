# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Convert between v1's two native weight files and KHAI's single model checkpoint."""
import argparse
import os
import tempfile
from pathlib import Path

import torch
from torch import nn

from khai_pytorch.ops.models.foundationpose.model import (
    RefineNet,
    ScoreNetMultiPair,
    load_release_weights,
)


def _heads():
    """Construct the v1 refiner and scorer modules."""
    return nn.ModuleDict({"refiner": RefineNet(), "scorer": ScoreNetMultiPair()})


def save_pair(heads, path, *, overwrite=True):
    """Publish a complete weight pair, including when replacing the previous epoch."""
    path = Path(path)
    with tempfile.NamedTemporaryFile(dir=path.parent, delete=False) as stream:
        partial = Path(stream.name)
        try:
            torch.save(
                {
                    "format": "foundationpose.v1",
                    "refiner": heads.refiner.state_dict(),
                    "scorer": heads.scorer.state_dict(),
                },
                stream,
            )
            stream.close()
            if overwrite:
                partial.replace(path)
            else:
                os.link(partial, path)
        finally:
            partial.unlink(missing_ok=True)


def load_pair(path):
    """Load both heads from a KHAI FoundationPose checkpoint onto the CPU."""
    state = torch.load(path, map_location="cpu", weights_only=True)
    if state.get("format") != "foundationpose.v1":
        raise ValueError("Expected a FoundationPose pair. Use scripts.weights pack with both released checkpoints.")
    heads = _heads()
    for name, head in heads.items():
        head.load_state_dict(state[name], strict=True)
    return heads


def main(argv=None):
    """Pack native v1 weights into a KHAI checkpoint or unpack it into separate files."""
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="action", required=True)
    pack = commands.add_parser("pack", help="Validate the two v1 checkpoints and combine them for KHAI")
    pack.add_argument("--refiner", type=Path, required=True)
    pack.add_argument("--scorer", type=Path, required=True)
    pack.add_argument("--output", type=Path, required=True)
    unpack = commands.add_parser("unpack", help="Export refiner.pth and scorer.pth for native v1 inference")
    unpack.add_argument("--checkpoint", type=Path, required=True)
    unpack.add_argument("--output", type=Path, required=True)
    args = parser.parse_args(argv)
    if args.action == "pack":
        heads = _heads()
        for name, head in heads.items():
            load_release_weights(head, getattr(args, name))
        args.output.parent.mkdir(parents=True, exist_ok=True)
        save_pair(heads, args.output, overwrite=False)
    else:
        heads = load_pair(args.checkpoint)
        if args.output.exists():
            raise FileExistsError(args.output)
        args.output.parent.mkdir(parents=True, exist_ok=True)
        with tempfile.TemporaryDirectory(dir=args.output.parent) as temp:
            destination = Path(temp) / "native"
            destination.mkdir()
            for name, head in heads.items():
                torch.save(head.state_dict(), destination / f"{name}.pth")
            destination.rename(args.output)


if __name__ == "__main__":
    main()
