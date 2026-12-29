# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""khai.op runtime (core/runtime): task adapters, gap analysis, the pack spec and model operations."""
import hashlib
import importlib.util
import json
import os
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import torch
from safetensors.torch import save_file

from khai.core.cv.container import MANIFESTS, CheckResult, Describe, Exit
from khai.core.cv.schema import PackManifest
from khai.core.cv.schema.packs import INFERENCE_SCRIPT
from khai.core.cv.vocab import Operation, analyzer_component
from khai.core.errors import ValidationError
from khai_data_services.ops.services import SERVICES
from khai.op import plugins
from khai.op.datasets import DatasetKind, dataset_index, dataset_rows
from khai_data_services.ops.services import snapshot_dataset
from khai.op.jobs import bind
from khai.op.jobs.binding import OperationIO
from khai.op.jobs.jobs import JobArtifacts
from khai.op.loader import discover, load_manifest
from khai.op.resolved import Resolved
from support import mgd_datasets, mgd_fixture_pack, resolved

from khai_pytorch.ops import checkpoints, scripts
from khai_pytorch.ops.pack import ModelPack


class TaskAnalyzerTests(unittest.TestCase):
    def test_every_model_has_an_analyzer_for_each_of_its_tasks(self):
        for model, pack in discover().items():
            for profile in load_manifest(pack)["tasks"]:
                with self.subTest(model=model, task=profile):
                    job = {"operation": Operation.ANALYZE.value, "model": model,
                           "options": {"task_profiles": [profile]}}
                    offered = {c.descriptor.id for provider in plugins.registries().components for c in provider(job)}
                    self.assertIn(analyzer_component(model, profile.split(".")[1]), offered)


class PackSpecTests(unittest.TestCase):
    def test_train_job_carries_the_binding_config_and_requested_epochs(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            pack = mgd_fixture_pack(root)
            binding = bind({"model": "mask-grounding-dino", "pack": str(pack), "config": {"device": "cpu"},
                            "options": {"binding_digest": "b" * 64}})
            self.assertEqual((binding.pack, binding.fingerprint, binding.config["device"]), (pack.resolve(), "b" * 64, "cpu"))
            for epochs in (None, 9):
                work = root / f"train-{epochs}"
                work.mkdir()
                job = binding.spec.job("train", binding, OperationIO(work, work, work, mining=work, training=work, epochs=epochs))
                self.assertEqual((job.get("epochs"), job["config"], job["pack"]), (epochs, binding.config, str(pack.resolve())))

    def test_a_native_job_carries_the_component_jobs_decision_values(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            binding = bind({"model": "mask-grounding-dino", "pack": str(mgd_fixture_pack(root)), "config": {"device": "cpu"}})
            values = resolved()
            job = binding.spec.job("evaluate", binding, OperationIO(root, root, root, dataset=root, scoring={"k": 1}, resolved=values))
            self.assertEqual(job["scoring"], {**values.scoring, "options": {"k": 1}})        # the plan's task options too
            self.assertEqual(job["options"]["methods"], values.options["methods"])
            self.assertNotIn("options", binding.spec.job("evaluate", binding, OperationIO(root, root, root, dataset=root)))

    def test_a_mine_job_carries_the_pool_the_resolved_params_and_the_exclusions(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            binding = bind({"model": "mask-grounding-dino", "pack": str(mgd_fixture_pack(root)), "config": {"device": "cpu"}})
            values = resolved({"methods": {"mining": {"default": "hybrid_mining", "hybrid_mining": {"max_samples": 7}}}})
            proxy, pool = root / "proxy", root / "pool"
            job = binding.spec.job("mine", binding, OperationIO(root, root, root, dataset=proxy, mining=pool,
                                                                exclude=("a", "b"), resolved=values))
            self.assertEqual((job["dataset"]["manifest"], job["pool"]["images"]),
                             (str(proxy / "annotations.jsonl"), str(pool / "images")))
            self.assertEqual(job["options"]["policy"], values.method("mining").params)
            self.assertEqual((job["options"]["policy"]["max_samples"], job["options"]["exclude"]), (7, ["a", "b"]))
            self.assertEqual(job["options"]["methods"]["mining"]["name"], "hybrid_mining")

    def test_a_job_naming_another_model_than_its_pack_is_refused(self):
        with tempfile.TemporaryDirectory() as directory:
            with self.assertRaises(ValueError):
                bind({"model": "segformer", "pack": str(mgd_fixture_pack(Path(directory))), "config": {}})


class JobValueTests(unittest.TestCase):
    """The worker takes every decision value from the Job and fails typed when one is missing."""

    def test_probe_counts_the_jobs_image_extensions(self):
        with tempfile.TemporaryDirectory() as directory:
            for name in ("a.png", "b.jpg", "c.txt"):
                (Path(directory) / name).write_text("x")
            probe = SERVICES[Operation.PROBE]
            self.assertEqual(probe({"uri": directory, "datasets": {"image_extensions": [".png"]}}, None)["image_count"], 1)
            self.assertEqual(probe({"uri": directory, "datasets": {"image_extensions": [".PNG", ".jpg"]}}, None)["image_count"], 2)
            with self.assertRaises(ValidationError) as missing:
                probe({"uri": directory}, None)
            self.assertIn("options.datasets", str(missing.exception))

    def test_the_embedding_space_and_pseudo_label_confidence_are_the_jobs(self):
        pack = ModelPack({"id": "toy", "tasks": ["segmentation.referring.v1"]}, ".", {})
        pack.resolved = resolved({"packs": {"embedding_space": {"name": "pooled", "version": 3}},
                                  "methods": {"auto_labeling": {"model_pseudo_label": {"min_confidence": 0.8}}}})
        self.assertEqual(pack.data_enhancer.embedding_space(), "toy.pooled.v3")
        self.assertEqual(pack.data_enhancer.pseudo_label_options()["score_threshold"], 0.8)
        bare = ModelPack({"id": "toy", "tasks": ["segmentation.referring.v1"]}, ".", {})
        for read in (bare.data_enhancer.embedding_space, bare.data_enhancer.pseudo_label_options):
            with self.subTest(read=read.__name__), self.assertRaises(ValidationError):
                read()

    def test_invalid_job_values_fail_typed(self):
        for values, read in (({"options": {"methods": {"mining": {"name": "knn_embedding", "params": {"top_k": 0}}}}},
                              lambda r: r.method("mining")),
                             ({"scoring": {"coco": {"iou_thresholds": [], "recall_points": 1, "area_ranges": {"all": None}}}},
                              lambda r: r.coco()),
                             ({"options": {"pool": {}}}, lambda r: r.identity_policy())):
            with self.subTest(values=values), self.assertRaises(ValidationError) as caught:
                read(Resolved.of(values))
            self.assertEqual(caught.exception.code, "invalid_arguments")


class ImageCheckTests(unittest.TestCase):
    """The programs of the image as it starts them: the suites' declaration of the models does not reach them, so
    what they know comes from the installed plug-in."""

    @staticmethod
    def khai_op(verb):
        return subprocess.run([sys.executable, "-m", "khai.op.cli", verb], capture_output=True, text=True)

    def test_describe_tells_a_host_about_every_model_of_the_image(self):
        completed = self.khai_op("describe")
        self.assertEqual(completed.returncode, Exit.SUCCEEDED, completed.stderr)
        capabilities = Describe.parse(json.loads(completed.stdout)).capabilities
        self.assertEqual(capabilities["models"], ["dinov3", "fast-foundation-stereo", "foundation-stereo", "foundationpose",
                                                  "mask-grounding-dino", "oneformer", "segformer", "siglip2",
                                                  "siglip2-pas"])
        self.assertEqual(sorted(capabilities[MANIFESTS]), capabilities["models"])
        for model, manifest in capabilities[MANIFESTS].items():
            with self.subTest(model=model):
                self.assertEqual(PackManifest.check(manifest, "manifest")["id"], model)

    def test_check_reports_the_runtime_the_gpu_and_every_model(self):
        """``khai-op check``: a JSON array of CheckResult (WorkerService adds them to the PreflightReport), each failed
        check with remediation; exit 0 ready, 40 not ready."""
        completed = self.khai_op("check")
        checks = [CheckResult.parse(check) for check in json.loads(completed.stdout)]
        names = [check.name for check in checks]
        self.assertEqual(names[:2], ["runtime", "device.cuda"])
        self.assertIn("model.mask-grounding-dino", names)
        ready = all(check.ok for check in checks if check.required)
        self.assertEqual(completed.returncode, Exit.SUCCEEDED if ready else Exit.NOT_READY)
        self.assertTrue(all(check.ok or check.remediation for check in checks))


class JobArtifactsTests(unittest.TestCase):
    """A Job verifies each staged object against its digest once: on its first read."""

    def setUp(self):
        self.directory = tempfile.TemporaryDirectory()
        self.inputs = Path(self.directory.name).resolve() / "inputs"
        self.inputs.mkdir()
        self.sha = hashlib.sha256(b"pixels").hexdigest()
        (self.inputs / self.sha).write_bytes(b"pixels")
        self.reference = {"uri": (self.inputs / self.sha).as_uri(), "sha256": self.sha, "schema": "khai.dataset-file.v1"}

    def tearDown(self):
        self.directory.cleanup()

    def job_artifacts(self):
        return JobArtifacts(self.inputs, Path(self.directory.name) / "outputs")

    def test_an_object_read_again_in_the_same_job_is_not_hashed_again(self):
        artifacts = self.job_artifacts()
        with mock.patch("khai.op.jobs.jobs.hashlib.sha256", wraps=hashlib.sha256) as hashed:
            self.assertEqual(artifacts.path(self.reference), self.inputs / self.sha)
            artifacts.verify_tree({"proxy": self.reference, "pool": [self.reference]})
        self.assertEqual(hashed.call_count, 1)

    def test_a_changed_input_is_refused_on_its_first_read(self):
        (self.inputs / self.sha).write_bytes(b"changed")
        with self.assertRaisesRegex(ValueError, "digest mismatch"):
            self.job_artifacts().path(self.reference)
        with self.assertRaisesRegex(ValueError, "digest mismatch"):              # a refused object is not remembered
            self.job_artifacts().verify_tree([self.reference])


@unittest.skipUnless(importlib.util.find_spec("torch") and importlib.util.find_spec("safetensors"),
                     "needs torch and safetensors (runs in the GPU image)")
class CheckpointFormatTests(unittest.TestCase):
    """A checkpoint's format is told by its content: a Job stages it by sha256, without a suffix."""

    def test_safetensors_and_torch_files_load_without_a_suffix(self):
        with tempfile.TemporaryDirectory() as directory:
            safetensors, pickled, empty = (Path(directory) / name for name in ("a" * 64, "b" * 64, "c" * 64))
            save_file({"w": torch.ones(2)}, str(safetensors))
            torch.save({"state_dict": {"w": torch.zeros(2)}}, pickled)
            empty.write_bytes(b"")
            self.assertEqual([checkpoints.is_safetensors(p) for p in (safetensors, pickled, empty)], [True, False, False])
            self.assertEqual(checkpoints.load(safetensors)["w"].tolist(), [1.0, 1.0])
            self.assertEqual(checkpoints.load(pickled)["state_dict"]["w"].tolist(), [0.0, 0.0])


class DatasetIndexTests(unittest.TestCase):
    """A planning check indexes a snapshot from its bundle and manifest; reading its rows for use verifies every object."""

    def test_a_snapshot_indexes_without_its_images_and_its_rows_need_them(self):
        with tempfile.TemporaryDirectory() as directory:
            artifacts = JobArtifacts(Path(directory) / "inputs", Path(directory) / "outputs")
            reference = mgd_datasets(artifacts, Path(directory) / "data")["proxy"]
            for name, file in artifacts.read_json(reference)["files"].items():
                if name.startswith("images/"):
                    (artifacts.root / file["sha256"]).unlink()                    # staged without its images
            _, rows, groups = dataset_index(JobArtifacts(artifacts.inputs, artifacts.root.parent), reference, "proxy")
            self.assertEqual((len(rows), len(groups)), (2, 2))                    # identity from the bundle's digests
            with self.assertRaises(FileNotFoundError):
                dataset_rows(JobArtifacts(artifacts.inputs, artifacts.root.parent), reference, "proxy")

    def test_a_home_relative_location_snapshots_like_its_absolute_path(self):
        with tempfile.TemporaryDirectory() as directory:
            artifacts = JobArtifacts(Path(directory) / "inputs", Path(directory) / "outputs")
            reference = mgd_datasets(artifacts, Path(directory) / "data")["proxy"]
            with mock.patch.dict(os.environ, {"HOME": directory}):
                self.assertEqual(snapshot_dataset(artifacts, "~/data/proxy", DatasetKind("proxy", "mgd.referring")), reference)


class ScriptCommandTests(unittest.TestCase):
    """The pack script commands the model stack offers ``khai-op`` (its ``Registries.commands`` provider)."""

    def test_the_command_names_are_inference_every_flow_but_predict_and_the_ops(self):
        tables = plugins.registries()
        commands = {}
        for provider in tables.commands:
            commands.update(provider(tables))
        self.assertEqual(set(commands), {INFERENCE_SCRIPT, Operation.QUANTIZE.value, Operation.EDIT_GRAPH.value,
                                         *(op.value for op in tables.flows if op != Operation.PREDICT)})
        self.assertLessEqual({"inference", "evaluate", "train", "infer", "export"}, set(commands))
        run = commands["export"]
        self.assertIs(run.func, scripts.script_main)
        self.assertEqual(run.args, ("export",))


if __name__ == "__main__":
    unittest.main()
