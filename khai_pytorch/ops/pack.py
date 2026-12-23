# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""ModelPack: one model family, assembled from DEFT components.

A pack names its component classes and implements ``build_model``::

    class MyPack(ModelPack):
        data_module_class = ".dataloader:MyDataModule"
        inferencer_class = ".scripts.inference:MyInferencer"
        evaluator_class = ".scripts.evaluate:MyEvaluator"       # optional (default: shared scoring)
        trainer_class = ".scripts.train:MyTrainer"
        embedder_class = ".scripts.embed:MyEmbedder"            # optional (default: no embedding)
        exporter_class = ".scripts.export:MyExporter"           # optional (default: no export)

        def build_model(self, checkpoint): ...
        def build_architecture(self): ...                          # optional: to load quantized checkpoints

A name is ``"module:Class"`` (relative to the pack's package when it starts with
``.``) or a class. Components share the pack's configuration and loaded model and
are imported and created on first use, so heavy imports wait until needed. ``load``/``predict``/``train`` delegate to them, so the core flows
work the same for every pack; a pack may still override them directly.

``load`` also reads a quantized checkpoint (``ops.quantization``: written by a quantize method): it restores the
quantized model on ``build_architecture``'s bare network and keeps how it was quantized in ``quantization``, so every
operation (evaluate, export ...) runs the quantized model unchanged.
"""
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass
import json
from pathlib import Path
from typing import Any

from khai.op.api import applied_overrides, resolve_override
from khai.op.api import MiningBatch
from khai_pytorch.ops.components.data_module import DataModule
from khai_pytorch.ops.components.embedder import Embedder
from khai_pytorch.ops.components.evaluator import Evaluator
from khai_pytorch.ops.components.exporter import Exporter
from khai_pytorch.ops.components.inferencer import Inferencer
from khai_pytorch.ops.components.trainer import Trainer
from khai_pytorch.ops.components.trainer import TrainingJob
from khai.core.cv.api import load
from khai.op.api import UnsupportedOperation
from khai.op.api import Component
from khai.op.api import NO_VALUES, Resolved
from khai_pytorch.ops import quantization


@dataclass(frozen=True)
class RowSet:
    """Annotation rows and the image root their files are relative to."""

    rows: Sequence[Mapping[str, Any]]
    images: str | Path


@dataclass(frozen=True)
class ScoreRequest:
    """One scoring round of hybrid mining: the failing proxy rows (the failure seeds), the pool rows, the Job's
    mining policy overrides and the pool sample ids to skip (already trained).
    """

    seeds: RowSet
    pool: RowSet
    policy: Mapping[str, Any]
    exclude: Iterable[str] = ()


SLOTS = ("data_module", "inferencer", "evaluator", "trainer", "embedder", "exporter")


def record_overrides(checkpoint: Path, applied: Mapping[str, Any]) -> None:
    """Add ``applied`` (slot -> {bundle, class}) to a checkpoint dictionary as ``khai_overrides``,
    written atomically; a checkpoint that is not a dictionary gets ``<name>.overrides.json`` beside it."""
    import torch  # noqa: PLC0415 - the ops image's framework, loaded only when a checkpoint is written

    state = torch.load(checkpoint, map_location="cpu", weights_only=False)
    if not isinstance(state, dict):
        checkpoint.with_name(checkpoint.name + ".overrides.json").write_text(json.dumps(applied, sort_keys=True))
        return
    temporary = checkpoint.with_name(checkpoint.name + ".recording")
    torch.save({**state, "khai_overrides": dict(applied)}, temporary)
    temporary.replace(checkpoint)


class ModelPack:
    """One model family: its DEFT component classes, configuration and loaded model; subclasses implement
    ``build_model``. Created with the pack's manifest, its folder and its resolved configuration; ``model`` stays
    None until ``load``.
    """

    data_module_class = DataModule
    inferencer_class = Inferencer
    evaluator_class = Evaluator
    trainer_class = Trainer
    embedder_class = Embedder
    exporter_class = Exporter
    resolved: Resolved = NO_VALUES  # the decision values of the Job the pack runs in (``flows.run`` sets them)
    # the slots a code bundle replaces for this Job (``options.overrides``: slot -> {bundle, class}) and the
    # folder its bundles are staged in (``flows.run`` sets both; ``khai.op.code.resolve_override``)
    overrides: Mapping[str, Any] = {}
    inputs_dir: Path | None = None
    quantize_exclude: tuple[str, ...] = ()  # module-name patterns the model is never quantized in (``fnmatch``)

    def __init__(self, manifest: Mapping[str, Any], pack_dir: str | Path, config: dict[str, Any]) -> None:
        self.manifest, self.pack_dir, self.config = manifest, Path(pack_dir), config
        self.model, self.checkpoint, self._components = None, None, {}
        self.quantization: Mapping[str, Any] | None = None  # how the loaded checkpoint was quantized, if it was

    def _component_class(self, name: str) -> type:
        """The class named by ``<name>_class``: a class or a ``"module:Class"`` name; replaced by the
        override this Job names for the slot (``overrides``), which must subclass it."""
        cls = getattr(self, f"{name}_class")
        if isinstance(cls, str):
            module, attribute = cls.split(":")
            cls = load(f"{module}:{attribute}", package=type(self).__module__.rpartition(".")[0])
        if name in self.overrides:
            if self.inputs_dir is None:
                raise UnsupportedOperation(f"overrides.{name}: the Job staged no bundle")
            cls = resolve_override(name, cls, self.overrides[name], self.inputs_dir)
        return cls

    @classmethod
    def slots(cls) -> dict[str, str]:
        """The pack's slots and the base class an override of each must subclass (``module:Class``),
        as the describe document publishes them."""
        found = {}
        for name in SLOTS:
            base = getattr(cls, f"{name}_class")
            found[name] = base if isinstance(base, str) else f"{base.__module__}:{base.__qualname__}"
        return found

    def _component(self, name: str) -> Component:
        """The component ``name`` of this pack, created on first use and kept."""
        if name not in self._components:
            self._components[name] = self._component_class(name)(self)
        return self._components[name]

    data = property(lambda self: self._component("data_module"))
    inferencer = property(lambda self: self._component("inferencer"))
    evaluator = property(lambda self: self._component("evaluator"))
    trainer = property(lambda self: self._component("trainer"))
    embedder = property(lambda self: self._component("embedder"))
    exporter = property(lambda self: self._component("exporter"))

    def build_model(self, checkpoint: str | Path) -> Any:
        """Build the network and load ``checkpoint``; return the model the components use."""
        raise UnsupportedOperation(f"{self.manifest['id']} does not implement build_model")

    def build_architecture(self) -> Any:
        """The network ``build_model`` builds, on the same device and dtype, without trained weights (a quantized
        checkpoint's weights are loaded into it).
        """
        raise UnsupportedOperation(f"{self.manifest['id']} cannot load quantized checkpoints (no build_architecture)")

    def prepare(self, operation: str) -> None:
        """Adjust the configuration for ``operation`` before ``load`` (e.g. the export device); default: nothing."""

    def load(self, checkpoint: str | Path) -> None:
        """Build the model from ``checkpoint`` for the components to use (``checkpoint`` is kept: a launched
        training's ranks load it again); a quantized checkpoint is restored on ``build_architecture`` and its record
        kept in ``quantization``.
        """
        self.checkpoint = Path(checkpoint)
        if not quantization.is_quantized(checkpoint):
            self.quantization, self.model = None, self.build_model(checkpoint)
            return
        quantized = quantization.read(checkpoint)
        self.quantization, self.model = quantized.quantization, quantized.restore(self.build_architecture())

    def predict(self, row: Mapping[str, Any], image_root: str | Path) -> Any:
        """One row's prediction in the task's format."""
        return self.inferencer.predict(row, image_root)

    def train(self, job: TrainingJob) -> Path:
        """Fine-tune on ``job.rows``; return the checkpoint written inside ``job.output``. The overrides
        the Job applied are recorded in it (``khai_overrides``) when it is a checkpoint dictionary."""
        checkpoint = self.trainer.fit(job)
        if self.overrides:
            record_overrides(Path(checkpoint), applied_overrides(self.overrides))
        return checkpoint

    def score(self, request: ScoreRequest) -> MiningBatch:
        """The mining scores of ``request``: the seeds' and the eligible pool rows' embeddings and, when the
        policy explores, each pool row's prediction evidence. A model that cannot score raises
        ``UnsupportedOperation``.
        """
        raise UnsupportedOperation(f"{self.manifest['id']} does not implement score")

    def export(self, output: str | Path) -> list[Path]:
        """Export the loaded model into ``output``; return the exported graph files."""
        return self.exporter.export(output)

    def selfcheck(self) -> dict[str, Any]:
        """Return ``{"facts": {...}, "blockers": [...]}`` beyond module and device checks (``khai-op selfcheck`` adds
        them to its result); never loads a checkpoint or data.
        """
        return {"facts": {}, "blockers": []}

    @staticmethod
    def report_epoch(epoch: int, epochs: int, **values: Any) -> None:
        """Print one JSON line (``{"epoch", "epochs", **values}``) to stdout after an epoch, for whoever runs the pack;
        a Job's live progress is ``Component.progress``.
        """
        print(json.dumps({"epoch": epoch, "epochs": epochs, **values}), flush=True)
