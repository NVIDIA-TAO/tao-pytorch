# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""The model pack's Job runtime, moved out of tao-khai's ``khai.op.jobs`` with the model stack that
owns it: the pack ``ModelSpec``, the bound ``PackBinding``, the task adapter glue and the native
``ModelOperation`` base. ``jobs.bind`` becomes ``bind`` here — the generic Job machinery
(``JobArtifacts``, ``JobContext``, ``invoke``, ``pack_directory``, ``component``) stays in
``khai.op.jobs``.
"""
from collections.abc import Mapping
from typing import Any

from khai.op.api import pack_directory
from khai.op.api import pack_config

from khai_pytorch.ops.runtime.binding import (
    ModelSpec,
    NativeRun,
    OperationIO,
    PackBinding,
    ScoredData,
)
from khai_pytorch.ops.runtime.operations import ModelOperation
from khai_pytorch.ops.runtime.packs import PackModelSpec
from khai_pytorch.ops.runtime.tasks import TaskAdapter, task_adapter


def bind(job: Mapping[str, Any]) -> PackBinding:
    """The Job's model binding: the pack, its configuration (manifest defaults beneath the host's) and the host
    binding's identity (``options.binding_digest``); raises ValueError when the pack is another model's.
    """
    pack = pack_directory(job)
    spec = PackModelSpec(pack)
    if spec.id != job["model"]:
        raise ValueError(f"Job model {job['model']} differs from pack {spec.id}")
    return PackBinding(spec.id, pack, pack_config(spec.manifest, job["config"]),
                       (job.get("options") or {}).get("binding_digest", ""), spec)


__all__ = ["ModelOperation", "ModelSpec", "NativeRun", "OperationIO", "PackBinding", "PackModelSpec",
           "ScoredData", "TaskAdapter", "bind", "pack_directory", "task_adapter"]
