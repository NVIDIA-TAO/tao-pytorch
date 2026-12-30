# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""The model stack's plug-in: predict/evaluate/train/infer/export flows, the method-backed components (distill,
quantize, edit_graph, measure, and generate: the synthetic method, ``zimage_t2i_v2``, which needs torch for its person
detector), the pack script commands and the built-in packs under ``models``, with the configurations of those that khai
does not have itself (``CONFIG``). ``khai-op describe`` tells a host about every one of them."""

from functools import partial
from pathlib import Path

from khai.core.cv.loading import load
from khai.core.cv.schema.packs import INFERENCE_SCRIPT
from khai.core.cv.vocab import ComponentId, ComponentKind, Module, Operation
from khai.op.components.base import method_components
from khai.op.jobs import bind
from khai.op.plugins import Registries, StackPlugin

from khai_pytorch.config import CONFIG

_ROOT = Path(__file__).resolve().parent

# component -> (kind, the module whose method does the work)
PACK_BACKED = {
    ComponentId.DEPLOYMENT_CHECKER: (ComponentKind.DEPLOYMENT_CHECKER, Module.MEASURE),
    ComponentId.DISTILLER: (ComponentKind.DISTILLER, Module.DISTILL),
    ComponentId.STUDENT_EVALUATOR: (ComponentKind.STUDENT_EVALUATOR, Module.MEASURE),
    ComponentId.QUANTIZER: (ComponentKind.QUANTIZER, Module.QUANTIZE),
    ComponentId.GRAPH_EDITOR: (ComponentKind.GRAPH_EDITOR, Module.EDIT_GRAPH),
    ComponentId.GENERATOR: (ComponentKind.GENERATOR, Module.SYNTHETIC),   # packless: the round's synthetic rows
}


def _components(job):
    """The model operation's component for the Job (``OPERATION_COMPONENTS`` bound), else ``[]``."""
    operation = Operation(job["operation"])
    components = load("khai_pytorch.ops.operations:OPERATION_COMPONENTS")
    return [components[operation](bind(job))] if operation in components else []


def _commands(tables: Registries):
    """The commands ``khai-op`` offers: the pack scripts (``inference`` plus every flow the active stacks
    registered but ``predict`` — read from the tables, so another stack's flows on a pack count too) and
    the ops of ``khai_pytorch.ops.commands``."""
    script_main = load("khai_pytorch.ops.scripts:script_main")
    names = [INFERENCE_SCRIPT, *(operation.value for operation in tables.flows
                                 if operation != Operation.PREDICT)]
    return {**{name: partial(script_main, name) for name in names}, **load("khai_pytorch.ops.commands:COMMANDS")}


def _register(tables: Registries) -> None:
    """Add the model stack's flows, components and script commands, and import its method packages."""
    flows = load("khai_pytorch.ops.flows")
    load("khai_pytorch.ops.methods")  # registers the model-gear methods

    tables.flows.update({Operation.PREDICT: flows.predict, Operation.EVALUATE: flows.evaluate,
                         Operation.TRAIN: flows.train, Operation.INFER: flows.infer,
                         Operation.EXPORT: flows.export})
    tables.components.append(_components)
    tables.components.append(method_components(PACK_BACKED))
    tables.commands.append(_commands)


BACKBONES = _ROOT / "models" / "backbones"


PLUGIN = StackPlugin(
    name="model",
    operations=frozenset({Operation.PREDICT, Operation.EVALUATE, Operation.TRAIN, Operation.INFER,
                          Operation.EXPORT, Operation.DISTILL, Operation.QUANTIZE, Operation.EDIT_GRAPH,
                          Operation.MEASURE, Operation.GENERATE}),
    packs_root=_ROOT / "models",
    packs_package="khai_pytorch.ops.models",
    config=CONFIG,
    register=_register,
    shared_sources=(
        _ROOT / "pack.py", _ROOT / "checkpoints.py", _ROOT / "components", _ROOT / "lightning",
        _ROOT / "objectives", _ROOT / "flows.py", _ROOT / "operations.py", _ROOT / "scripts.py",
        _ROOT / "models" / "backbones", _ROOT / "models" / "siglip2"),
)
