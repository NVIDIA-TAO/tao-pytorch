# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""One torchrun rank of a launched training run (``khai_pytorch.ops.lightning.launch``)::

    python -m khai_pytorch.ops.lightning.rank --pack DIR --config config.json --job job.json --checkpoint FILE --relay FILE

It builds the pack from its folder and the resolved configuration, loads the checkpoint, and trains the job; rank zero
relays its progress to the supervising Job process through ``--relay``.
"""
import argparse
from collections.abc import Sequence
import json
import os
from pathlib import Path

from khai_pytorch.ops.components.trainer import TrainingJob
from khai_pytorch.ops.lightning.launch import RelayProgress
from khai.op.progress import NO_PROGRESS, active
from khai.op.loader import load_entry, load_manifest


def main(argv: Sequence[str] | None = None) -> None:
    """Train one rank of a launched run."""
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("pack", "config", "job", "checkpoint", "relay"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    args = parser.parse_args(argv)
    manifest = load_manifest(args.pack)
    pack = load_entry(args.pack, manifest)(manifest, args.pack, json.loads(args.config.read_text()))
    pack.load(args.checkpoint)
    job = TrainingJob(**json.loads(args.job.read_text()))
    progress = RelayProgress(args.relay) if int(os.environ.get("RANK", "0")) == 0 else NO_PROGRESS
    with active(progress):
        pack.train(job)


if __name__ == "__main__":
    main()
