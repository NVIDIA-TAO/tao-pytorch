# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Experiment tracking for Lightning training: Weights & Biases from the experiment's ``wandb`` section
(``khai_pytorch.config.common.common_config.WandBConfig``).

Tracking is off unless ``wandb.enable``. The run lives under the operation output's ``tracking/`` directory (an
``offline`` run is synced later with ``wandb sync``); ``online`` needs ``WANDB_API_KEY`` in the worker's environment,
put there by the credential provider, never in a config, a Job or a log. The configuration a run records has its
secret-looking values redacted. ``tracking/run.json`` tells the operation which run it was (``PackResult.tracking``).
Only rank zero tracks.
"""
from collections.abc import Mapping
import importlib.util
import json
from pathlib import Path
from typing import Any

from pytorch_lightning.loggers import WandbLogger

from khai.core.cv.schema.packs import OutputFile
from khai.core.cv.validation import atomic_json

PROVIDER = "wandb"
RUN_FILE = "run.json"                           # tracking/run.json: the run this training tracked
SECRET_WORDS = ("key", "token", "password", "secret", "credential")
REDACTED = "<redacted>"


def tracking_dir(output: str | Path) -> Path:
    """Where an operation's experiment tracker writes: ``<output>/tracking``."""
    return Path(output) / OutputFile.TRACKING.value


def public_config(value: Any) -> Any:
    """``value`` with every non-empty value under a secret-looking key (``SECRET_WORDS``) redacted."""
    if isinstance(value, Mapping):
        return {key: REDACTED if value[key] not in (None, "") and any(word in str(key).lower() for word in SECRET_WORDS)
                else public_config(value[key]) for key in value}
    if isinstance(value, (list, tuple)):
        return [public_config(item) for item in value]
    return value


def wandb_options(config: Mapping[str, Any]) -> Mapping[str, Any] | None:
    """The experiment's enabled ``wandb`` section, or None (no section, or tracking off)."""
    options = config.get(PROVIDER)
    return options if isinstance(options, Mapping) and options.get("enable") else None


def build_loggers(config: Mapping[str, Any], output: str | Path) -> list[Any]:
    """The Lightning loggers ``config`` enables: a ``WandbLogger`` when ``wandb.enable``, else none.

    Raises ValueError when tracking is enabled without the optional ``wandb`` package (``khai.op[tracking]``).
    """
    options = wandb_options(config)
    if options is None:
        return []
    if importlib.util.find_spec("wandb") is None:   # the logger imports it lazily: fail here, before training starts
        raise ValueError("wandb.enable requires the optional wandb package (khai.op[tracking])")
    directory = tracking_dir(output)
    directory.mkdir(parents=True, exist_ok=True)
    return [WandbLogger(project=options["project"], name=options.get("name") or None, entity=options.get("entity") or None,
                        group=options.get("group") or None, tags=list(options.get("tags") or ()),
                        id=options.get("run_id") or None, offline=options.get("mode", "offline") == "offline",
                        save_dir=str(directory), dir=str(directory), config=public_config(config),
                        save_code=bool(options.get("save_code")), sync_tensorboard=bool(options.get("sync_tensorboard")),
                        **({"reinit": True} if options.get("reinit") else {}))]


def finish(loggers: list[Any], output: str | Path, failed: bool) -> None:
    """End each tracking run (rank zero) and record it in ``tracking/run.json``."""
    for logger in loggers:
        run = getattr(logger, "_experiment", None)
        if run is None:
            continue
        mode = "offline" if logger._offline else "online"
        atomic_json(tracking_dir(output) / RUN_FILE, {"provider": PROVIDER, "mode": mode, "project": logger._project,
                                                      "run_id": run.id, "url": None if mode == "offline" else run.url,
                                                      "directory": OutputFile.TRACKING.value})
        run.finish(exit_code=1 if failed else 0)
    # wandb links logs (some outside the output, e.g. ~/.cache/wandb) and its latest run: the manifest lists only the
    # run's own files, once.
    for link in [path for path in tracking_dir(output).rglob("*") if path.is_symlink()]:
        link.unlink()


def tracked_run(output: str | Path) -> dict[str, Any] | None:
    """The run ``tracking/run.json`` records for an operation's output, or None."""
    path = tracking_dir(output) / RUN_FILE
    return json.loads(path.read_text()) if path.is_file() else None


__all__ = ["PROVIDER", "build_loggers", "finish", "public_config", "tracked_run", "tracking_dir", "wandb_options"]
