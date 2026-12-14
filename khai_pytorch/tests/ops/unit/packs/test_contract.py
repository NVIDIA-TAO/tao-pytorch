# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Contract, shared scoring and the khai-op runner, exercised with the template pack on CPU."""
import contextlib
import hashlib
import importlib.util
import io
import json
import shutil
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np
import torch

try:
    from pycocotools import mask as mask_api
    from pycocotools.coco import COCO
    from pycocotools.cocoeval import COCOeval
except ImportError:  # optional: the RLE/box-map comparisons skip without it
    mask_api = COCO = COCOeval = None

from khai.core.cv.container import RESULT_FILE, JobRequest, Stage
from khai.core.cv.payloads import OPERATION_TYPE
from khai.core.cv.schema import LAYOUT
from khai.op import tasks
from khai.op.cli import selfcheck
from khai.op.components import ScoringContext
from khai.op.loader import discover, layout_issues, load_entry, load_manifest
from khai.op.tasks.common import decode_rle
from khai.op.tasks.segmentation import referring
from khai_pytorch.ops.plugin import PLUGIN as MODEL_PLUGIN
from support import job_values, resolved, with_job_values

TEMPLATE = MODEL_PLUGIN.packs_root / "_template"


TORCH = importlib.util.find_spec("torch") is not None  # torch-dependent tests run in the GPU image

SCORED = ScoringContext(resolved=resolved())  # scoring under the Job's protocol (COCO), profile options

def rle(mask):
    """Uncompressed column-major COCO RLE of a boolean mask."""
    flat, counts, value, run = mask.T.reshape(-1), [], False, 0
    for pixel in flat:
        if bool(pixel) != value:
            counts.append(run)
            value, run = bool(pixel), 0
        run += 1
    counts.append(run)
    return {"size": list(mask.shape), "counts": counts}


def row(mask, image_id=1):
    regions = [] if mask is None else [{"mask": rle(mask)}]
    return {"image_id": image_id, "file_name": f"{image_id}.png",
            "grounding": {"expression_id": 0, "sent_id": 0, "expression": "the object", "regions": regions}}


class ContractTests(unittest.TestCase):
    def test_builtin_and_template_manifests_are_valid_and_templates_are_not_discovered(self):
        packs = discover()
        self.assertIn("mask-grounding-dino", packs)
        self.assertEqual(load_manifest(TEMPLATE)["id"], "my-model")
        self.assertNotIn("my-model", packs)

    def test_every_builtin_pack_and_the_template_follow_the_standard_layout(self):
        for pack in [*discover().values(), TEMPLATE]:
            with self.subTest(pack=pack.name):
                missing = []
                if pack.name == "foundationpose":
                    # Pose estimation has no shared scoring, gap analysis or data enhancement tasks.
                    manifest = load_manifest(pack)
                    self.assertEqual(manifest["operations"], ["train", "infer"])
                    self.assertEqual(load_entry(pack, manifest).__name__, "FoundationPosePack")
                    missing = ["scripts/evaluate.py", "scripts/analyze.py", "scripts/enhance.py"]
                self.assertEqual(layout_issues(pack), [f"{name} ({LAYOUT[name]})" for name in missing])
        with tempfile.TemporaryDirectory() as directory:
            self.assertEqual(len(layout_issues(directory)), len(LAYOUT))

    def test_invalid_manifests_and_duplicate_ids_are_rejected(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            for change in ({"operations": ["teleport"]}, {"entry": "no-class"}, {"id": "Bad Id"}, {"contract_version": 2}):
                pack = root / "bad"
                shutil.rmtree(pack, ignore_errors=True)
                shutil.copytree(TEMPLATE, pack)
                manifest = {**load_manifest(TEMPLATE), **change}
                (pack / "manifest.json").write_text(json.dumps(manifest))
                with self.subTest(change=change), self.assertRaises(ValueError):
                    load_manifest(pack)
            shutil.rmtree(root / "bad")
            for name in ("one", "two"):
                shutil.copytree(TEMPLATE, root / name)
            with self.assertRaisesRegex(ValueError, "Duplicate"):
                discover(root)


class ReferringScoringTests(unittest.TestCase):
    def test_numpy_rle_decoding_matches_pycocotools(self):
        if mask_api is None:
            self.skipTest("pycocotools is not installed")
        generator = np.random.default_rng(3)
        for _ in range(20):
            mask = generator.random((7, 11)) > .6
            mask[3, 4] = True
            encoded = rle(mask)
            np.testing.assert_array_equal(referring.ground_truth(row(mask)), mask)
            compressed = mask_api.frPyObjects(encoded, 7, 11)
            compressed["counts"] = compressed["counts"].decode()
            np.testing.assert_array_equal(decode_rle(compressed, 7, 11), mask)

    def test_scores_target_presence_and_overlap_like_the_original_worker(self):
        target = np.zeros((4, 4), dtype=bool)
        target[:2, :2] = True
        half = np.zeros((4, 4), dtype=bool)
        half[:2, :1] = True
        cases = [(None, {"mask": None, "no_target": True}, (True, True, 0, 0, 1.0)),
                 (None, {"mask": half, "no_target": False}, (True, False, 0, 0, 0.0)),
                 (target, {"mask": half, "no_target": True}, (False, True, 0, 0, 0.0)),
                 (target, {"mask": np.zeros((4, 4), bool), "no_target": False}, (False, True, 0, 0, 0.0)),
                 (target, {"mask": half, "no_target": False}, (False, False, 2, 4, 0.5))]
        for ground, prediction, expected in cases:
            with self.subTest(expected=expected):
                value = referring.TASK.score(row(ground, image_id=4) if ground is not None else {**row(None), "height": 4, "width": 4}, prediction)
                self.assertEqual((value["gt_nt"], value["pred_nt"], value["I"], value["U"], value["cIoU"]), expected)
        with self.assertRaisesRegex(ValueError, "resolution"):
            referring.TASK.score(row(target), {"mask": np.ones((2, 2), bool), "no_target": False})


class DetectionTests(unittest.TestCase):
    def test_box_map_matches_pycocotools(self):
        if COCO is None:
            self.skipTest("pycocotools is not installed")
        rng = np.random.default_rng(7)
        images, annotations, detections, rows, predictions = [], [], [], [], []
        for image in range(1, 9):
            images.append({"id": image, "width": 200, "height": 200})
            row = {"image_id": image, "file_name": f"{image}.png", "annotations": []}
            boxes = []
            for _ in range(rng.integers(1, 5)):
                x, y = rng.uniform(0, 140, 2)
                w, h = rng.uniform(15, 60, 2)
                label = int(rng.integers(1, 4))
                row["annotations"].append({"class_id": label, "box": [x, y, x + w, y + h]})
                annotations.append({"id": len(annotations) + 1, "image_id": image, "category_id": label, "bbox": [x, y, w, h],
                                    "area": w * h, "iscrowd": 0})
                for _ in range(rng.integers(0, 3)):  # Jittered true positives and duplicates.
                    jx, jy = rng.normal(0, 6, 2)
                    boxes.append({"class_id": label, "box": [x + jx, y + jy, x + jx + w, y + jy + h], "score": float(rng.uniform(.05, 1))})
            for _ in range(rng.integers(0, 3)):  # Pure false positives.
                x, y = rng.uniform(0, 160, 2)
                boxes.append({"class_id": int(rng.integers(1, 4)), "box": [x, y, x + 30, y + 30], "score": float(rng.uniform(.05, 1))})
            for b in boxes:
                x0, y0, x1, y1 = b["box"]
                detections.append({"image_id": image, "category_id": b["class_id"], "bbox": [x0, y0, x1 - x0, y1 - y0], "score": b["score"]})
            rows.append(row)
            predictions.append({"boxes": boxes})
        with contextlib.redirect_stdout(io.StringIO()):
            gt = COCO()
            gt.dataset = {"images": images, "annotations": annotations, "categories": [{"id": c} for c in (1, 2, 3)]}
            gt.createIndex()
            evaluation = COCOeval(gt, gt.loadRes(detections), "bbox")
            evaluation.evaluate()
            evaluation.accumulate()
            evaluation.summarize()
        boxes = tasks.get("detection.boxes.v1")
        metrics = boxes.metrics([boxes.score(r, p, SCORED) for r, p in zip(rows, predictions)], SCORED)
        self.assertAlmostEqual(metrics["bbox_map"], evaluation.stats[0], places=6)
        self.assertAlmostEqual(metrics["bbox_map_50"], evaluation.stats[1], places=6)


@unittest.skipUnless(TORCH, "needs torch")
class RunnerTests(unittest.TestCase):
    def setUp(self):
        self.directory = tempfile.TemporaryDirectory()
        self.root = Path(self.directory.name)
        self.pack = self.root / "pack"
        shutil.copytree(TEMPLATE, self.pack)
        mask = np.zeros((3, 3), dtype=bool)
        mask[1, 1] = True
        self.data = self.root / "data.jsonl"
        rows = [{**row(mask, i), "embedding": [1.0, i / 10], "embedding_space": "fixture.v1"} for i in range(3)]
        self.data.write_text("".join(json.dumps(r) + "\n" for r in rows))
        self.pool = self.root / "pool.jsonl"
        pool = [{**row(mask, 10 + i), "embedding": vector, "embedding_space": "fixture.v1"} for i, vector in enumerate([[1, 0], [0, 1]])]
        self.pool.write_text("".join(json.dumps(r) + "\n" for r in pool))
        self.checkpoint = self.root / "initial.pth"
        torch.save({"score": torch.zeros(1)}, self.checkpoint)

    def tearDown(self):
        self.directory.cleanup()

    def job(self, operation, **extra):
        """``khai-op run`` of one native PackJob as the host starts it: the JobRequest in ``<operation>.json`` (the Job's
        directory is the root), the outputs in ``<operation>/``. The job's paths are absolute inside the Job's
        directory, so nothing is staged in ``--inputs``."""
        payload = with_job_values({"contract_version": 1, "operation": operation, "model": "my-model",
                                   "pack": str(self.pack), "checkpoint": str(self.checkpoint),
                                   "config": {"device": "cpu"}, "output": ".", **extra})
        key = hashlib.sha256(json.dumps(payload, sort_keys=True).encode()).hexdigest()   # a changed job is a new Job
        request = {"operation": operation, "payload_type": OPERATION_TYPE, "payload": payload, "plan_id": "plan_r",
                   "project_id": "project_r", "run_id": "run_r", "step_id": operation, "stage": Stage.RUN.value,
                   "idempotency_key": key}
        path = self.root / f"{operation}.json"
        path.write_text(json.dumps(JobRequest.check(request, "job")))
        return subprocess.run([sys.executable, "-m", "khai.op.cli", "run", "--job", str(path),
                               "--inputs", str(self.root), "--outputs", str(self.root / operation)],
                              capture_output=True, text=True, check=False)

    def job_error(self, operation, **extra):
        """The message of the error a failed Job writes into its ``result.json``."""
        self.assertNotEqual(self.job(operation, **extra).returncode, 0)
        return json.loads((self.root / operation / RESULT_FILE).read_text())["error"]["message"]

    def test_khai_op_runs_predict_evaluate_and_train_through_the_shared_flows(self):
        dataset = {"dataset": {"manifest": str(self.data), "images": str(self.root)}}
        evaluated = self.job("evaluate", **dataset)
        self.assertEqual(evaluated.returncode, 0, evaluated.stderr)
        result = json.loads((self.root / "evaluate/result.json").read_text())
        self.assertEqual(result["metrics"], {"mean_expression_iou": 0.0})  # The template predicts no target.
        measurements = json.loads((self.root / "evaluate" / result["measurements"]).read_text())
        self.assertEqual([m["img_id"] for m in measurements], [0, 1, 2])
        self.assertEqual(self.job("predict", **dataset).returncode, 0)
        self.assertNotIn("metrics", json.loads((self.root / "predict/result.json").read_text()))
        trained = self.job("train", training={"manifest": str(self.data), "images": str(self.root)}, epochs=3)
        self.assertEqual(trained.returncode, 0, trained.stderr)
        self.assertEqual([json.loads(line)["epoch"] for line in trained.stdout.splitlines() if line.startswith('{"epoch"')], [1, 2, 3])
        result = json.loads((self.root / "train/result.json").read_text())
        trained_score = torch.load(self.root / "train" / result["checkpoint"], weights_only=True)["score"].item()
        self.assertGreater(trained_score, 0)  # SGD moved the placeholder parameter toward its target.

    def test_khai_op_runs_analyze_mine_and_pseudo_label(self):
        dataset = {"dataset": {"manifest": str(self.data), "images": str(self.root)}}
        analyzed = self.job("analyze", **dataset)
        self.assertEqual(analyzed.returncode, 0, analyzed.stderr)
        report = json.loads((self.root / "analyze/gap_report.json").read_text())
        self.assertEqual((report["bad_sample_count"], report["failures"][0]["kind"]), (3, "referring.false_absence"))
        policy = {"top_k": 1, "max_samples": 5, "similarity_threshold": 0.5, "embedding_space": "fixture.v1"}
        mined = self.job("mine", **dataset, pool={"manifest": str(self.pool), "images": str(self.root)},
                         options={"policy": policy, "exclude": []})
        self.assertEqual(mined.returncode, 0, mined.stderr)
        selected = [json.loads(line) for line in (self.root / "mine/selected.jsonl").read_text().splitlines()]
        self.assertEqual([r["image_id"] for r in selected], [10])  # Only [1, 0] is near the failing queries.
        self.assertIn("requires options.policy", self.job_error("mine", **dataset, pool={"manifest": str(self.pool), "images": str(self.root)}))
        labeled = self.job("pseudo_label", **dataset)
        self.assertEqual(labeled.returncode, 0, labeled.stderr)
        rows = [json.loads(line) for line in (self.root / "pseudo_label/labeled.jsonl").read_text().splitlines()]
        self.assertEqual([r["grounding"]["regions"] for r in rows], [[], [], []])  # Template predicts no target.
        self.assertIn("does not declare operation embed", self.job_error("embed", **dataset))

    def test_khai_op_runs_a_copied_packs_scripts_by_folder(self):
        values = self.root / "values.json"                  # the host-resolved decision values (python -m khai.core.cv values)
        values.write_text(json.dumps(job_values()))
        common = ["--pack", str(self.pack), "--checkpoint", str(self.checkpoint), "--data", str(self.data), "--images", str(self.root),
                  "--values", str(values)]
        for command, extra in (("evaluate", []), ("train", ["--epochs", "2"]), ("inference", [])):
            completed = subprocess.run([sys.executable, "-m", "khai.op.cli", command, *common, *extra,
                                        "--output", str(self.root / f"cli-{command}")], capture_output=True, text=True, check=False)
            self.assertEqual(completed.returncode, 0, completed.stderr)
        self.assertEqual(json.loads((self.root / "cli-evaluate/result.json").read_text())["metrics"], {"mean_expression_iou": 0.0})
        predictions = [json.loads(line) for line in (self.root / "cli-inference/predictions.jsonl").read_text().splitlines()]
        self.assertEqual([(p["image_id"], p["no_target"], p["mask"]) for p in predictions], [(0, True, None), (1, True, None), (2, True, None)])

    def test_runner_rejects_undeclared_operations_and_mismatched_jobs(self):
        manifest = load_manifest(self.pack)
        (self.pack / "manifest.json").write_text(json.dumps({**manifest, "operations": ["predict"], "supports_epochs": False}))
        dataset = {"dataset": {"manifest": str(self.data), "images": str(self.root)}}
        self.assertIn("does not declare operation evaluate", self.job_error("evaluate", **dataset))
        self.assertIn("does not declare operation train", self.job_error("train", training=dataset["dataset"]))
        (self.pack / "manifest.json").write_text(json.dumps({**manifest, "supports_epochs": False}))
        self.assertIn("does not support per-experiment epochs", self.job_error("train", training=dataset["dataset"], epochs=2))
        renamed = {**manifest, "id": "other-model"}
        (self.pack / "manifest.json").write_text(json.dumps(renamed))
        self.assertIn("differs from pack other-model", self.job_error("predict", **dataset))

    def test_selfcheck_reports_missing_modules_as_blockers(self):
        self.assertTrue(selfcheck(self.pack, {"device": "cpu"})["ready"])
        manifest = load_manifest(self.pack)
        manifest["requirements"]["modules"].append("khai_module_that_does_not_exist")
        (self.pack / "manifest.json").write_text(json.dumps(manifest))
        result = selfcheck(self.pack, {"device": "cpu"})
        self.assertFalse(result["ready"])
        self.assertIn("Missing package: khai_module_that_does_not_exist", result["blockers"])


if __name__ == "__main__":
    unittest.main()
