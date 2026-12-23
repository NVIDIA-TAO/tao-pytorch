# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""The DEFT component base classes, exercised with a toy pack on CPU."""
import contextlib
import importlib.util
import io
import json
from pathlib import Path
import tempfile
import unittest


import numpy as np
import torch

from khai.core.cv.container import CANCEL_FILE, PROGRESS_FILE
from khai.op.progress import Cancelled, Pace, Progress, active
from khai_pytorch.ops.components.data_module import DataModule
from khai_pytorch.ops.components.embedder import EMBED_PHASE, Embedder
from khai_pytorch.ops.components.evaluator import Evaluator
from khai_pytorch.ops.components.inferencer import Inferencer
from khai_pytorch.ops.pack import ModelPack
from khai_pytorch.ops.components.trainer import Trainer
from khai_pytorch.ops.components.trainer import TrainingJob
from khai.op.resolved import Resolved
from support import resolved

MANIFEST = {"id": "toy", "tasks": ["segmentation.referring.v1"]}
RESOLVED = resolved()                                   # the decision values a host puts into every Job


def job_pack(manifest=MANIFEST, config=None):
    """A pack inside a Job: it has the Job's decision values (``flows.run`` sets them)."""
    pack = ModelPack(manifest, ".", config or {})
    pack.resolved = RESOLVED
    return pack


TORCH = importlib.util.find_spec("torch") is not None  # torch-dependent tests run in the GPU image

def measurement(image_id, **outcome):
    """One expression's measurement; ``outcome`` overrides ``gt_nt``, ``pred_nt`` (no target) and ``iou``."""
    outcome = {"gt_nt": False, "pred_nt": False, "iou": 1.0, **outcome}
    return {"img_id": image_id, "expr_id": 0, "sent_id": 0, "gt_nt": outcome["gt_nt"], "pred_nt": outcome["pred_nt"],
            "I": 0, "U": 0, "cIoU": outcome["iou"]}


def row(image_id, regions=({},)):
    return {"image_id": image_id, "file_name": f"{image_id}.png",
            "grounding": {"expression_id": 0, "sent_id": 0, "expression": "the object", "regions": list(regions)}}


class ToyData(DataModule):
    def load_sample(self, row, image_root):
        return torch.tensor([float(row["image_id"]), 1.0]), torch.tensor(float(row["image_id"]) * 2)


class ToyTrainer(Trainer):
    clip_norm = 0.5

    def accumulation_steps(self):
        return 2

    def build_optimizer(self):
        return torch.optim.SGD(self.model.parameters(), lr=0.01)

    def training_step(self, sample):
        features, target = sample
        return (self.model(features).squeeze() - target) ** 2

    def save_checkpoint(self, path):
        torch.save(self.model.state_dict(), path)


class ToyPack(ModelPack):
    data_module_class = ToyData
    trainer_class = ToyTrainer


@unittest.skipUnless(TORCH, "needs torch")
class TrainerTests(unittest.TestCase):
    def test_base_loop_matches_a_hand_written_reference(self):
        rows = [row(i) for i in range(5)]
        torch.manual_seed(0)
        reference = torch.nn.Linear(2, 1)
        pack = ToyPack(MANIFEST, ".", {})
        pack.model = torch.nn.Linear(2, 1)
        pack.model.load_state_dict(reference.state_dict())
        # Reference: accumulate 2 samples (last group of 1), clip to 0.5, SGD, two epochs.
        optimizer = torch.optim.SGD(reference.parameters(), lr=0.01)
        for _ in range(2):
            optimizer.zero_grad()
            for position in range(5):
                features, target = ToyData(pack).load_sample(rows[position], ".")
                loss = (reference(features).squeeze() - target) ** 2
                (loss / min(2, 5 - (position // 2) * 2)).backward()
                if (position + 1) % 2 == 0 or position == 4:
                    torch.nn.utils.clip_grad_norm_(reference.parameters(), 0.5)
                    optimizer.step()
                    optimizer.zero_grad()
        with tempfile.TemporaryDirectory() as directory, contextlib.redirect_stdout(io.StringIO()) as printed:
            path = pack.train(TrainingJob(rows, ".", directory, epochs=2))
            log = json.loads((Path(directory) / "training.json").read_text())
            self.assertTrue(path.is_file())
        for left, right in zip(pack.model.parameters(), reference.parameters()):
            torch.testing.assert_close(left, right)
        self.assertEqual([entry["epoch"] for entry in log], [1, 2])
        self.assertEqual([json.loads(line)["epochs"] for line in printed.getvalue().splitlines()], [2, 2])

    def test_nonfinite_loss_and_unimplemented_hooks_fail_clearly(self):
        class Exploding(ToyTrainer):
            def training_step(self, sample):
                return torch.tensor(float("nan"), requires_grad=True)

        pack = ToyPack(MANIFEST, ".", {})
        pack.model, pack.trainer_class = torch.nn.Linear(2, 1), Exploding
        with tempfile.TemporaryDirectory() as directory, self.assertRaisesRegex(ValueError, "nonfinite"):
            pack.train(TrainingJob([row(1)], ".", directory, epochs=1))
        bare = ModelPack(MANIFEST, ".", {})
        bare.model = torch.nn.Linear(2, 1)
        with self.assertRaisesRegex(ValueError, "does not implement Trainer.build_optimizer"):
            bare.trainer.fit(TrainingJob([row(1)], ".", ".", epochs=1))

    def test_shuffled_order_is_seeded(self):
        pack = ToyPack(MANIFEST, ".", {"seed": 4})
        trainer = type("Shuffled", (ToyTrainer,), {"shuffle": True})(pack)
        self.assertEqual(trainer.order(10, 0), trainer.order(10, 0))
        self.assertNotEqual(trainer.order(10, 0), list(range(10)))


class InferencerAndEvaluatorTests(unittest.TestCase):
    def test_predict_runs_preprocess_forward_postprocess_in_context(self):
        calls = []

        class Recording(Inferencer):
            @contextlib.contextmanager
            def context(self):
                calls.append("enter")
                yield
                calls.append("exit")

            def forward(self, inputs):
                calls.append(("forward", inputs))
                return "raw"

            def postprocess(self, outputs, inputs, row):
                calls.append(("postprocess", outputs))
                return {"mask": None, "no_target": True}

        class Data(DataModule):
            def load_sample(self, row, image_root):
                calls.append(("load", False))
                return "inputs"

        pack = type("Pack", (ModelPack,), {"inferencer_class": Recording, "data_module_class": Data})(MANIFEST, ".", {})
        self.assertEqual(pack.predict(row(1), "."), {"mask": None, "no_target": True})
        self.assertEqual(calls, ["enter", ("load", False), ("forward", "inputs"), ("postprocess", "raw"), "exit"])

    def test_extra_metrics_cannot_redefine_the_task_metric(self):
        class Bad(Evaluator):
            def extra_metrics(self, measurements):
                return {"mean_expression_iou": 1.0}

        pack = ModelPack(MANIFEST, ".", {})
        self.assertEqual(pack.evaluator.metrics([measurement(1, iou=.5)]), {"mean_expression_iou": .5})
        with self.assertRaisesRegex(ValueError, "may not redefine"):
            Bad(pack).metrics([measurement(1)])

    def test_models_cannot_change_how_the_task_is_scored(self):
        for method in ("measure", "metrics", "evaluate", "task_options"):
            with self.subTest(method=method), self.assertRaisesRegex(TypeError, "may not override the shared task scoring"):
                type("Custom", (Evaluator,), {method: lambda self, *args: None})

    def test_the_plans_scoring_options_win_over_the_model_config(self):
        semantic = {"id": "toy", "tasks": ["segmentation.semantic.v1"]}
        pack = ModelPack(semantic, ".", {"task_options": {"class_ids": [0, 1]}})
        self.assertEqual(pack.evaluator.task_options["class_ids"], [0, 1])     # one pack used on its own
        pack.resolved = Resolved.of({"scoring": {"options": {"class_ids": [0, 1, 2], "ignore_index": 0}}})   # the job's
        self.assertEqual(pack.evaluator.task_options, {"class_ids": [0, 1, 2], "ignore_index": 0})


class ToyEmbedder(Embedder):
    """Each row's stored ``vector``, as the model would produce it."""

    embedding_name = "pooled"

    def embed_one(self, row, image_root):
        return row["vector"]


class EmbedderTests(unittest.TestCase):
    def test_embed_keeps_the_models_float32_values_by_sample_id(self):
        pack = type("Pack", (ModelPack,), {"embedder_class": ToyEmbedder})(MANIFEST, ".", {})
        pack.resolved = RESOLVED
        rows = [{**row(1), "vector": np.float32([3, 4])}, {**row(2), "vector": [0.5, 0]}]
        vectors = pack.embedder.embed(rows, ".")
        self.assertEqual(list(vectors), ['[1, 0, 0]', '[2, 0, 0]'])
        self.assertEqual([vector.tolist() for vector in vectors.values()], [[3.0, 4.0], [0.5, 0.0]])   # not normalized
        self.assertTrue(all(vector.dtype == np.float32 for vector in vectors.values()))
        self.assertEqual(pack.embedder.embedding_space(), f"toy.pooled.v{RESOLVED.embedding_space()['version']}")
        for vector in ([0, 0], [1, float("nan")], [], [[1, 0]]):
            with self.subTest(vector=vector), self.assertRaisesRegex(ValueError, "finite, nonempty, nonzero"):
                pack.embedder.embed([{**row(3), "vector": vector}], ".")

    def test_a_pack_without_an_embedder_does_not_implement_embed(self):
        with self.assertRaisesRegex(ValueError, "does not implement Embedder.embed_one"):
            job_pack().embedder.embed([row(1)], ".")


def expression(image_id, expression_id):
    """A referring row: one expression of image ``image_id``."""
    return {"image_id": image_id, "file_name": f"{image_id}.png",
            "grounding": {"expression_id": expression_id, "sent_id": 0, "expression": f"object {expression_id}",
                          "regions": [{}]}}


class RowEmbedder(ToyEmbedder):
    """Implements only ``embed_one`` (the vector of a row's sample): records the rows it embedded."""

    def __init__(self, pack):
        super().__init__(pack)
        self.embedded = []

    def embed_one(self, row, image_root):
        self.embedded.append(row)
        return [row["image_id"], row["grounding"]["expression_id"] + 1.0]


class ImageEmbedder(ToyEmbedder):
    """Embeds rows from their image only, ``size`` at a time (``batches``: the rows of each batch it embedded);
    ``on_batch`` runs after each batch.
    """

    def __init__(self, pack, size, on_batch=lambda: None):
        super().__init__(pack)
        self.size, self.on_batch, self.batches = size, on_batch, []

    def embed_key(self, row):
        return row["file_name"]

    def embed_many(self, rows, image_root):
        for start in range(0, len(rows), self.size):
            batch = rows[start:start + self.size]
            self.batches.append(batch)
            self.on_batch()
            yield from ([row["image_id"], 2.0] for row in batch)


def embedder_pack(embedder_class, *args):
    """``embedder_class`` on a Job pack (it has the Job's decision values)."""
    return embedder_class(job_pack(), *args)


class EmbedderEmbedTests(unittest.TestCase):
    def test_rows_of_one_image_are_embedded_once_in_batches(self):
        rows = [expression(image, index) for index in range(3) for image in (3, 1, 2)] + [expression(4, 0)]
        embedder = embedder_pack(ImageEmbedder, 3)
        vectors = embedder.embed(rows, ".")
        self.assertEqual([[row["image_id"] for row in batch] for batch in embedder.batches], [[1, 2, 3], [4]])
        self.assertEqual(list(vectors), [embedder.task.sample_id(row) for row in rows])  # every row, in row order
        for row in rows:
            np.testing.assert_allclose(vectors[embedder.task.sample_id(row)], [row["image_id"], 2.0])

    def test_a_pack_with_only_embed_one_embeds_each_sample(self):
        rows = [expression(1, 0), expression(1, 1), expression(2, 0), expression(1, 0)]   # the last repeats a sample
        embedder = embedder_pack(RowEmbedder)
        vectors = embedder.embed(rows, ".")
        self.assertEqual(len(embedder.embedded), 3)
        self.assertEqual(list(vectors), [embedder.task.sample_id(row) for row in rows[:3]])
        for row in rows:
            np.testing.assert_allclose(vectors[embedder.task.sample_id(row)],
                                       [row["image_id"], row["grounding"]["expression_id"] + 1.0])
        self.assertEqual(embedder_pack(RowEmbedder).embed([], "."), {})

    def test_each_input_ticks_the_progress_and_a_cancel_stops_between_batches(self):
        rows = [expression(image, index) for image in range(5) for index in range(2)]
        with tempfile.TemporaryDirectory() as folder:
            folder = Path(folder)
            with active(Progress(folder, Pace(every_s=0, poll_s=0))):
                embedder_pack(ImageEmbedder, 2).embed(rows, ".")
            lines = [json.loads(line) for line in (folder / PROGRESS_FILE).read_text().splitlines()]
            self.assertEqual([(line["phase"], line["step"], line["of"]) for line in lines],
                             [(EMBED_PHASE, step, 5) for step in range(5)])
            embedder = embedder_pack(ImageEmbedder, 2, (folder / CANCEL_FILE).touch)
            with active(Progress(folder, Pace(every_s=0, poll_s=0))), self.assertRaises(Cancelled):
                embedder.embed(rows, ".")
            self.assertEqual(len(embedder.batches), 1)

    def test_a_batch_hook_must_give_one_vector_per_input(self):
        class Short(ImageEmbedder):
            def embed_many(self, rows, image_root):
                yield from list(super().embed_many(rows, image_root))[:-1]

        with self.assertRaises(ValueError):
            embedder_pack(Short, 2).embed([expression(1, 0), expression(2, 0)], ".")


class ModelPackTests(unittest.TestCase):
    def test_components_named_as_strings_are_imported_lazily(self):
        pack = type("Pack", (ModelPack,), {"evaluator_class": "khai_pytorch.ops.components.evaluator:Evaluator",
                                            "embedder_class": "khai.op.missing:Nothing"})(MANIFEST, ".", {})
        self.assertIsInstance(pack.evaluator, Evaluator)
        self.assertIs(pack.evaluator, pack.evaluator)  # One instance per pack.
        with self.assertRaises(ModuleNotFoundError):
            pack.embedder
        self.assertIsInstance(ModelPack(MANIFEST, ".", {}).embedder, Embedder)
        with self.assertRaisesRegex(RuntimeError, "load a checkpoint"):
            ModelPack(MANIFEST, ".", {}).trainer.model


if __name__ == "__main__":
    unittest.main()
