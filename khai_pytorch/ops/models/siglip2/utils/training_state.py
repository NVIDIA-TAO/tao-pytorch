# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Portable SigLIP2 weights, periodic and metric-ranked checkpoints, and which settings a resumed run may change.

Recovery itself is the core trainer's epoch-boundary ``resume.ckpt`` (``khai_pytorch.ops.lightning``); a run resumes
from it only under the same model, PEFT, data and training settings (``check_compatible``).
"""
import os
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import torch

from khai_pytorch.ops.models.siglip2.utils.checkpoint import CHECKPOINT_VERSION
from khai_pytorch.ops.models.siglip2.utils.lora import merge_lora

# train.* settings a resumed run may change: where it writes, how it checkpoints and how long it trains.
RESUMABLE_TRAIN_KEYS = frozenset({"resume_training_checkpoint_path", "results_dir", "checkpointer", "checkpoint_interval",
                                  "checkpoint_interval_unit", "num_epochs", "log_every_n_steps"})


@dataclass
class TrainingState:
    """Where a run is (epoch, position in it, optimizer steps) and its kept best checkpoints ``(score, path)``."""

    epoch: int = 0
    batch: int = 0
    step: int = 0
    best: list = field(default_factory=list)

    @property
    def checkpoint_epoch(self) -> int:
        """The current epoch for a step save, or the completed epoch for an epoch save."""
        return self.epoch + int(self.batch > 0)


def lora_settings(config: dict[str, Any]) -> dict[str, dict] | None:
    """Describe only adapters actually inserted by the active PEFT policy."""
    peft = config["peft"]
    if not peft["enabled"]:
        return None
    return {name: peft[name] for name in ("vision", "text") if peft[name]["mode"] == "lora"} or None


def atomic_save(value: Any, path: Path) -> None:
    """Replace a checkpoint only after torch.save completes; remove failed partial writes."""
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + f".tmp-{os.getpid()}")
    try:
        torch.save(value, temporary)
        temporary.replace(path)
    finally:
        temporary.unlink(missing_ok=True)


def save_weights(pack: Any, path: Path) -> None:
    """Write portable merged weights readable without enabling PEFT at inference."""
    state = merge_lora(pack.model.inner.state_dict(), lora_settings(pack.config))
    atomic_save({"khai_siglip2_checkpoint_version": CHECKPOINT_VERSION, "khai_model": pack.manifest["id"],
                 "config": pack.config, "state_dict": state}, path)


class TrainingCheckpoints:
    """Write periodic and metric-ranked weights within one operation output."""

    def __init__(self, pack: Any, output: Path) -> None:
        """Resolve and validate checkpoint paths before training begins."""
        self.pack = pack
        self.policy = pack.config["train"]["checkpointer"]
        self.directory = Path(self.policy["dirpath"]) if self.policy["dirpath"] else output
        if not self.directory.resolve().is_relative_to(output.resolve()):
            raise ValueError("train.checkpointer.dirpath must remain inside the operation output")

    def periodic(self, state: TrainingState) -> None:
        """Save periodic weights unless active top-K selection replaces their history."""
        if self.policy["enable_topk"] and self.policy["replace_periodic"]:
            return
        path = self.directory / f"model_epoch_{state.checkpoint_epoch:03d}_step_{state.step}.pth"
        save_weights(self.pack, path)

    def best(self, state: TrainingState, metrics: dict[str, float]) -> None:
        """Keep the best K evaluated checkpoints without overwriting a better same-name result."""
        if not self.policy["enable_topk"] or not metrics:
            return
        monitor = self.policy["monitor"]
        if monitor not in metrics:
            raise ValueError(f"Unknown checkpoint monitor: {monitor}")
        score = metrics[monitor]
        if not torch.isfinite(torch.tensor(score)):
            raise ValueError("Checkpoint monitor must be finite")
        filename = self.policy["filename"].format(epoch=state.checkpoint_epoch, step=state.step)
        if self.policy["auto_insert_metric_name"]:
            filename += "_" + monitor.replace("/", "_") + f"_{score:.6f}"
        path = self.directory / (filename + ".pth")
        if not path.resolve().is_relative_to(self.directory.resolve()):
            raise ValueError("Checkpoint filename must remain inside its directory")
        previous = next((value for value, name in state.best if name == str(path)), None)
        maximize = self.policy["mode"] == "max"
        if previous is not None and ((maximize and previous >= score) or (not maximize and previous <= score)):
            return
        ranked = [item for item in state.best if item[1] != str(path)] + [(score, str(path))]
        ranked.sort(reverse=maximize)
        keep, remove = ranked[:self.policy["save_top_k"]], ranked[self.policy["save_top_k"]:]
        if any(name == str(path) for _, name in keep):
            save_weights(self.pack, path)
        for _, name in remove:
            candidate = Path(name)
            if candidate.resolve().is_relative_to(self.directory.resolve()):
                candidate.unlink(missing_ok=True)
        state.best = keep


def check_compatible(previous: dict[str, Any], current: dict[str, Any]) -> None:
    """Raise ValueError unless a run configured as ``previous`` may resume under ``current``: the same model, PEFT,
    data and regularization, and the same training settings except ``RESUMABLE_TRAIN_KEYS``. Older recovery metadata
    names (``model.type``, ``dataset.train.type``, ``export.format``) are read as the current ones.
    """
    for section, old, new in (
        (previous["model"], "type", "variant"),
        (previous["dataset"]["train"], "type", "dataset_type"),
        (previous["export"], "format", "export_format"),
    ):
        if old in section:
            if new in section and section[new] != section[old]:
                raise ValueError(f"Recovery config contains conflicting {old} and {new} values")
            section[new] = section.pop(old)
    for key in ("model", "peft", "dataset", "regularization"):
        if previous[key] != current[key]:
            raise ValueError(f"Cannot resume with changed {key} settings")
    for key in previous["train"]:
        if key not in RESUMABLE_TRAIN_KEYS and previous["train"][key] != current["train"].get(key):
            raise ValueError(f"Cannot resume with changed train.{key}")
