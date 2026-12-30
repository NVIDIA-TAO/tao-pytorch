# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Several local training processes for one Job: torchrun under the Job's process.

``launch`` writes the pack's configuration and the training job beside the output (``.torchrun-*``, removed after),
starts ``torch.distributed.run`` with ``python -m khai_pytorch.ops.lightning.rank`` per process and supervises it:

* the Job's process stays the only writer of ``progress.jsonl``: rank zero relays its latest progress update through a
  file, which the supervisor ticks into the Job's progress;
* the supervisor's ticks check the Job's cancel file and deadline; ``Cancelled`` (or any failure) stops the whole
  process group (SIGTERM, then SIGKILL), so no rank publishes a checkpoint after it;
* the ranks' output goes to ``distributed.log``; the run succeeds only with ``model.pth`` in the output.

The parent frees its copy of the model first: the ranks load their own.
"""
from dataclasses import asdict
import json
import os
from pathlib import Path
import signal
import subprocess
import sys
import tempfile
from typing import Any

from khai.core.cv.loading import optional_module
from khai.core.cv.schema.packs import OutputFile
from khai.op.progress import Progress, Update

torch = optional_module("torch")

RANK_MODULE = "khai_pytorch.ops.lightning.rank"
DISTRIBUTED_LOG = "distributed.log"
POLL_S = 0.25             # how often the supervisor relays progress and checks the Job
STOP_GRACE_S = 10         # SIGTERM to SIGKILL
TRAIN_PHASE = "train"
LOCAL_ADDRESS = "127.0.0.1"   # every rank runs in this container


def _signal_group(process: subprocess.Popen, sig: signal.Signals) -> None:
    """Signal the ranks' process group; one that already exited is no error."""
    try:
        os.killpg(process.pid, sig)
    except ProcessLookupError:
        pass


def read_relay(path: Path) -> Update | None:
    """Rank zero's latest relayed update, or None (none yet, or caught mid-replace)."""
    try:
        return Update(**json.loads(path.read_text()))
    except (OSError, ValueError, TypeError):
        return None


def command(pack: Any, directory: Path, processes: int) -> list[str]:
    """The torchrun command line of one run of ``processes`` local ranks.

    The ranks meet at ``LOCAL_ADDRESS``. Without it torchrun takes the host's name, which a container without a
    network cannot resolve: the ranks would then wait for each other for ever.
    """
    return [sys.executable, "-m", "torch.distributed.run", "--standalone", "--local-addr", LOCAL_ADDRESS,
            "--nproc_per_node", str(processes),
            "-m", RANK_MODULE, "--pack", str(Path(pack.pack_dir).resolve()), "--config", str(directory / "config.json"),
            "--job", str(directory / "job.json"), "--checkpoint", str(Path(pack.checkpoint).resolve()),
            "--relay", str(directory / "progress.json")]


def launch(pack: Any, job: Any, progress: Progress) -> Path:
    """Train ``job`` (a ``TrainingJob``) on ``pack.trainer.world_size()`` local processes; return ``model.pth``."""
    trainer = pack.trainer
    if trainer.num_nodes() != 1:
        raise ValueError("Multi-node training needs an external torchrun rendezvous on each node")
    output = Path(job.output).resolve()
    output.mkdir(parents=True, exist_ok=True)
    pack.model = None
    if torch is not None and torch.cuda.is_available():
        torch.cuda.empty_cache()
    with tempfile.TemporaryDirectory(prefix=".torchrun-", dir=output) as name:
        directory = Path(name)
        (directory / "config.json").write_text(json.dumps(pack.config, allow_nan=False, default=str))
        values = asdict(job)
        values["image_root"], values["output"] = str(Path(values["image_root"]).resolve()), str(output)
        (directory / "job.json").write_text(json.dumps(values, default=str, allow_nan=False))
        relay, relayed = directory / "progress.json", None
        with (output / DISTRIBUTED_LOG).open("w") as log:
            process = subprocess.Popen(command(pack, directory, trainer.world_size()), stdout=log,
                                       stderr=subprocess.STDOUT, start_new_session=True)
            try:
                while process.poll() is None:
                    update = read_relay(relay)
                    if update is not None and update != relayed:
                        relayed = update
                    progress.tick(relayed or Update(TRAIN_PHASE, message="Starting distributed training"))
                    try:
                        process.wait(timeout=POLL_S)
                    except subprocess.TimeoutExpired:
                        continue
                if process.returncode:
                    raise RuntimeError(f"Distributed training failed ({process.returncode}); see {DISTRIBUTED_LOG}")
            finally:
                if process.poll() is None:
                    _signal_group(process, signal.SIGTERM)
                    try:
                        process.wait(timeout=STOP_GRACE_S)
                    except subprocess.TimeoutExpired:
                        _signal_group(process, signal.SIGKILL)
                        process.wait()
    checkpoint = output / OutputFile.CHECKPOINT.value
    if not checkpoint.is_file():
        raise RuntimeError("Distributed training returned without a final checkpoint")
    return checkpoint


class RelayProgress(Progress):
    """Rank zero's progress: its latest update, rewritten atomically into ``path`` on every tick (one small file; the
    supervisor rate-limits the Job's lines); it never cancels (the supervisor does).
    """

    def __init__(self, path: Path) -> None:
        self.path = Path(path)

    def tick(self, update: Update) -> None:
        """Replace the relayed update with ``update``; a write failure is ignored (progress is a report)."""
        values = asdict(update)
        if values["metrics"] is not None:
            values["metrics"] = {name: float(value) for name, value in values["metrics"].items()}
        temporary = self.path.with_name(self.path.name + ".tmp")
        try:
            temporary.write_text(json.dumps(values))
            temporary.replace(self.path)
        except (OSError, TypeError, ValueError):   # progress is a report: it never fails training
            pass

    def check(self) -> None:
        """Never cancels: the supervisor checks the Job's cancel file and deadline."""

    def finish(self, message: str) -> None:
        """Nothing to finish: the supervisor writes the Job's end line."""


__all__ = ["DISTRIBUTED_LOG", "RANK_MODULE", "RelayProgress", "command", "launch", "read_relay"]
