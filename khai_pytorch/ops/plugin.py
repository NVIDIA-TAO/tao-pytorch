# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""The model stack's plug-in: predict/evaluate/train/infer/export/embed/score flows, the pack-backed methods
(distill, quantize, measure), the pack script commands, the built-in packs under ``_model/models``
and the model gear's decisions (``gear/decisions``: the fit ladder and the student search), which a
``decide`` Job runs."""

from functools import partial
from pathlib import Path

from khai.core.cv.api import INFERENCE_SCRIPT, MEASURE_MODULE, Operation, load
from khai.op.api import (
    Registries,
    StackPlugin,
    method_components,
    register_gear_decisions,
)

from khai_pytorch import contracts
from khai_pytorch.gear.decisions import DECISIONS
from khai_pytorch.ops.modules import Module
from khai_pytorch.ops.names import PROVIDES, StackOperation
from khai_pytorch.ops.runtime import bind

_ROOT = Path(__file__).resolve().parent

# component -> (kind, the model-gear module whose method does the work)
PACK_BACKED = {
    "checkpoint.measure": (contracts.CHECKPOINT_MEASURER, MEASURE_MODULE),
    "student.distill": (contracts.DISTILLER, Module.DISTILL),
    "student.evaluate": (contracts.STUDENT_EVALUATOR, MEASURE_MODULE),
    "student.quantize": (contracts.QUANTIZER, Module.QUANTIZE),
}


def _components(job):
    """The model operation's component for the Job (``OPERATION_COMPONENTS`` bound), else ``[]``."""
    operation = job["operation"]
    components = load("khai_pytorch.ops.operations:OPERATION_COMPONENTS")
    return [components[operation](bind(job))] if operation in components else []


def _commands(tables: Registries):
    """The pack script commands ``khai-op`` offers: ``inference`` plus every registered flow but
    ``predict``."""
    script_main = load("khai_pytorch.ops.scripts:script_main")
    offered = [INFERENCE_SCRIPT, *(operation for operation in tables.flows if operation != StackOperation.PREDICT)]
    return {name: partial(script_main, name) for name in offered}


def _register(tables: Registries) -> None:
    """Add the model stack's flows, components, script commands and decisions, and import its method
    packages."""
    flows = load("khai_pytorch.ops.flows")
    load("khai_pytorch.ops.methods")  # registers the model-gear methods

    tables.flows.update({StackOperation.PREDICT: flows.predict, StackOperation.EVALUATE: flows.evaluate,
                         StackOperation.TRAIN: flows.train, StackOperation.INFER: flows.infer,
                         StackOperation.EXPORT: flows.export, StackOperation.EMBED: flows.embed,
                         StackOperation.SCORE: flows.score})
    tables.components.append(_components)
    tables.components.append(method_components(PACK_BACKED))
    tables.commands.append(_commands)
    tables.scorers.update(load("khai_pytorch.scoring:SCORERS"))
    register_gear_decisions(tables, DECISIONS)


BACKBONES = _ROOT / "models" / "backbones"


PLUGIN = StackPlugin(
    name="model",
    operations=frozenset({StackOperation.PREDICT, StackOperation.EVALUATE, StackOperation.TRAIN, StackOperation.INFER,
                          StackOperation.EXPORT, StackOperation.EMBED, StackOperation.SCORE, StackOperation.DISTILL,
                          StackOperation.QUANTIZE, StackOperation.MEASURE, Operation.DECIDE}),
    packs_root=_ROOT / "models",
    packs_package="khai_pytorch.ops.models",
    config_package="khai_pytorch.config.models",
    tasks_package="khai_pytorch.config.tasks",
    scoring_package="khai_pytorch.scoring",
    gear_root=_ROOT.parent / "gear",
    provides=PROVIDES,
    # the pack slots (``ModelPack.slots()``) an approved code bundle may replace for one Job
    pack_slots={
        "data_module": "khai_pytorch.ops.components.data_module:DataModule",
        "inferencer": "khai_pytorch.ops.components.inferencer:Inferencer",
        "evaluator": "khai_pytorch.ops.components.evaluator:Evaluator",
        "trainer": "khai_pytorch.ops.components.trainer:Trainer",
        "embedder": "khai_pytorch.ops.components.embedder:Embedder",
        "exporter": "khai_pytorch.ops.components.exporter:Exporter",
    },
    register=_register,
    khai_api={"op": 1, "core": 1},
)
