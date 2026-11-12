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


from types import SimpleNamespace

import torch

from khai_data_services.ops.components.data_enhancer import DataEnhancer
from khai.op import tasks
from khai_pytorch.ops.components.data_module import DataModule
from khai_pytorch.ops.components.evaluator import Evaluator
from khai_pytorch.ops.components.inferencer import Inferencer
from khai_pytorch.ops.pack import ModelPack
from khai_pytorch.ops.components.trainer import Trainer
from khai_data_services.ops.methods.mining import select_neighbors
from khai.op.vectors import unit
from khai_pytorch.ops.components.trainer import TrainingJob
from khai_data_services.ops.components.data_enhancer import MiningRequest, RowSet
from khai.op.resolved import Resolved
from khai.core.errors import ValidationError
from support import resolved

MANIFEST = {"id": "toy", "tasks": ["segmentation.referring.v1"]}
RESOLVED = resolved()                                   # the decision values a host puts into every Job
KNN = dict(RESOLVED.method("mining").params)            # complete knn_embedding params, as a Job carries them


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


class DataEnhancerTests(unittest.TestCase):
    def test_neighbor_selection_respects_top_k_threshold_merging_and_ties(self):
        queries = {"q1": unit([1, 0]), "q2": unit([0, 1])}
        pool = {"a": unit([1, 0]), "b": unit([1, 0.1]), "c": unit([0, 1]), "d": unit([-1, 0])}
        matches = select_neighbors(queries, pool, {**KNN, "top_k": 2, "max_samples": 10, "similarity_threshold": 0.5})
        self.assertEqual([m["sample_id"] for m in matches], ["a", "c", "b"])
        self.assertEqual([m["query_sample_id"] for m in matches], ["q1", "q2", "q1"])
        self.assertEqual(len(select_neighbors(queries, pool, {**KNN, "top_k": 2, "max_samples": 1, "similarity_threshold": 0.5})), 1)
        self.assertEqual(select_neighbors(queries, {}, {**KNN, "top_k": 1, "max_samples": 1, "similarity_threshold": 0}), [])
        with self.assertRaisesRegex(ValueError, "dimensions differ"):
            select_neighbors(queries, {"x": unit([1, 0, 0])}, {**KNN, "top_k": 1, "max_samples": 1, "similarity_threshold": 0})
        with self.assertRaises(ValidationError):            # incomplete params: nothing is filled in from defaults
            select_neighbors(queries, pool, {"top_k": 2, "max_samples": 1, "similarity_threshold": 0.5})
        with self.assertRaisesRegex(ValueError, "nonzero"):
            unit([0, 0])

    def test_mine_queries_only_failing_samples_and_skips_excluded_rows(self):
        def embedded(r, vector):
            return {**r, "embedding": vector, "embedding_space": "fixture"}
        proxy = [embedded(row(1), [1, 0]), embedded(row(2), [0, 1])]
        pool = [embedded(row(10), [1, 0]), embedded(row(11), [1, 0.01]), embedded(row(12), [0, 1])]
        pack = job_pack()
        report = pack.gap_analyzer.analyze(SimpleNamespace(rows=proxy, measurements=[measurement(1, pred_nt=True, iou=0), measurement(2)], predictions=None))
        selection = pack.data_enhancer.mine(MiningRequest(report, RowSet(proxy, "."), RowSet(pool, "."), {"top_k": 5, "max_samples": 5, "similarity_threshold": .9,
                                            "embedding_space": "fixture"}, ['[10, 0, 0]']))
        self.assertEqual(selection["query_sample_ids"], ['[1, 0, 0]'])
        self.assertEqual([r["image_id"] for r in selection["rows"]], [11])
        with self.assertRaisesRegex(ValueError, "does not implement DataEnhancer.embed_one"):
            pack.data_enhancer.embed(proxy, ".")


class ModelPackTests(unittest.TestCase):
    def test_components_named_as_strings_are_imported_lazily(self):
        pack = type("Pack", (ModelPack,), {"evaluator_class": "khai_pytorch.ops.components.evaluator:Evaluator",
                                            "data_enhancer_class": "khai.op.missing:Nothing"})(MANIFEST, ".", {})
        self.assertIsInstance(pack.evaluator, Evaluator)
        self.assertIs(pack.evaluator, pack.evaluator)  # One instance per pack.
        with self.assertRaises(ModuleNotFoundError):
            pack.data_enhancer
        self.assertIsInstance(pack.gap_analyzer, tasks.get(MANIFEST["tasks"][0]).gap_analyzer)
        self.assertIsInstance(ModelPack(MANIFEST, ".", {}).data_enhancer, DataEnhancer)
        with self.assertRaisesRegex(RuntimeError, "load a checkpoint"):
            ModelPack(MANIFEST, ".", {}).trainer.model


if __name__ == "__main__":
    unittest.main()
