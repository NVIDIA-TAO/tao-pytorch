# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""TrainOp trains on the plan's synthetic sets beside its own data: their rows follow the training rows, their images
are moved beside the training data's, and a set that repeats a sample or an image of the training or validation data,
or of another set, is refused."""
import json
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace

from khai.core.cv.vocab import Role
from khai.op.components.data import child
from khai.op.datasets import dataset_rows
from khai.op.jobs.jobs import JobArtifacts
from khai_pytorch.ops.methods.synthetic.zimage_t2i_v2 import snapshot
from khai_pytorch.ops.operations import TrainOp

FORMAT = "retrieval.identities"


class Data:
    """Datasets written as snapshots in one Job's artifact store, and the training folder the native run reads."""

    def __init__(self, test):
        folder = tempfile.TemporaryDirectory()
        test.addCleanup(folder.cleanup)
        self.root = Path(folder.name)
        self.artifacts = JobArtifacts(self.root / "inputs", self.root / "outputs")
        self.workspace = self.root / "workspace"
        self.workspace.mkdir()
        self.sets = 0

    def dataset(self, ids, folder, contents=None):
        """A snapshot of one row per id, each with its own image (``contents``: the images' bytes)."""
        self.sets += 1
        source = self.root / f"source-{self.sets}"
        source.mkdir()
        rows, images = [], []
        for number, sample in enumerate(ids):
            image = source / f"{sample}.jpg"
            image.write_bytes((contents or {}).get(sample, f"{folder} {sample}").encode())
            rows.append({"sample_id": sample, "file_name": f"{folder}/{sample}.jpg", "identity": f"person-{sample}"})
            images.append(image)
        return snapshot(self.artifacts, self.root / f"snapshot-{self.sets}", rows, images)

    def rows(self, reference):
        return dataset_rows(self.artifacts, reference, Role.TRAINING)

    def generated(self, ids, folder, contents=None):
        """A generator result of these rows."""
        return {"count": len(ids), "sample_ids": list(ids), "dataset": self.dataset(ids, folder, contents),
                "provenance": {}}

    def captioned(self, images, folder, prefix=""):
        """A generator result as pas-sdg writes one: three captioned rows (easy, medium, hard) per image, all three
        on that image's one file."""
        self.sets += 1
        source = self.root / f"source-{self.sets}"
        source.mkdir()
        rows, files = [], []
        for name in images:
            image = source / f"{name}.jpg"
            image.write_bytes(f"{folder} {name}".encode())
            for level in ("e", "m", "h"):
                rows.append({"sample_id": f"{prefix}{name}_{level}", "file_name": f"{folder}/{name}.jpg",
                             "identity": f"person-{prefix}{name}"})
                files.append(image)
        dataset = snapshot(self.artifacts, self.root / f"snapshot-{self.sets}", rows, files)
        return {"count": len(rows), "sample_ids": [row["sample_id"] for row in rows], "dataset": dataset,
                "provenance": {}}


def train_op():
    return TrainOp(SimpleNamespace(model="siglip2-pas", fingerprint="b" * 64, format=FORMAT,
                                   profile="embedding.retrieval.v1"))


class GeneratedSetsTests(unittest.TestCase):
    def setUp(self):
        self.data = Data(self)
        self.pool = self.data.rows(self.data.dataset(["p1", "p2"], "pool"))
        self.validation = self.data.rows(self.data.dataset(["v1"], "proxy", {"v1": "validation image"}))
        self.training = self.data.root / "training"                      # the materialized training data
        (self.training / "images" / "pool").mkdir(parents=True)
        self.manifest = self.data.root / "selection.jsonl"
        self.manifest.write_text(json.dumps(self.pool[1]["p1"]) + "\n")

    def with_generated(self, sets):
        call = SimpleNamespace(artifacts=self.data.artifacts, workspace=self.data.workspace)
        op = train_op()
        return op._with_generated(call, op._generated_sets({"generated": sets}), (self.pool, self.validation),
                                  self.training, self.manifest)

    def test_the_synthetic_rows_follow_the_training_rows_and_their_images_sit_beside_the_training_data(self):
        rounds = [self.data.generated(["g2a", "g2b"], "sdg-i2"), self.data.generated(["g3a"], "sdg-i3")]

        manifest, ids = self.with_generated(rounds)

        rows = [json.loads(line) for line in manifest.read_text().splitlines()]
        self.assertEqual([row["sample_id"] for row in rows], ["p1", "g2a", "g2b", "g3a"])
        self.assertEqual(ids, ["g2a", "g2b", "g3a"])
        self.assertEqual((self.training / "images" / "sdg-i3" / "g3a.jpg").read_text(), "sdg-i3 g3a")

    def test_a_round_that_made_nothing_is_skipped_and_without_any_set_the_manifest_is_unchanged(self):
        nothing = {"count": 0, "sample_ids": [], "dataset": None, "provenance": {"reason": "it mined"}}

        self.assertEqual(self.with_generated([nothing]), (self.manifest, []))
        self.assertEqual(train_op()._generated_provenance([]), {})

    def test_a_set_repeating_a_pool_sample_is_refused(self):
        with self.assertRaises(ValueError):
            self.with_generated([self.data.generated(["p2"], "sdg-i2")])

    def test_a_set_repeating_a_validation_image_is_refused(self):
        with self.assertRaises(ValueError):
            self.with_generated([self.data.generated(["g1"], "sdg-i2", {"g1": "validation image"})])

    def test_two_sets_sharing_a_sample_are_refused(self):
        rounds = [self.data.generated(["g1"], "sdg-i2"), self.data.generated(["g1"], "sdg-i3")]

        with self.assertRaisesRegex(ValueError, "repeat"):
            self.with_generated(rounds)

    def test_the_captioned_rows_of_one_image_train_on_its_one_file(self):
        made = self.data.captioned(["g1", "g2"], "sdg-round-2")

        manifest, ids = self.with_generated([made])

        rows = [json.loads(line) for line in manifest.read_text().splitlines()]
        self.assertEqual([row["sample_id"] for row in rows], ["p1", *made["sample_ids"]])
        self.assertEqual(ids, made["sample_ids"])
        folder = self.training / "images" / "sdg-round-2"
        self.assertEqual(sorted(path.name for path in folder.iterdir()), ["g1.jpg", "g2.jpg"])
        self.assertEqual((folder / "g2.jpg").read_text(), "sdg-round-2 g2")

    def test_the_trainer_reads_every_synthetic_image_as_a_file_inside_the_training_images_folder(self):
        made = self.data.captioned(["g1", "g2"], "sdg-round-2")

        manifest, _ = self.with_generated([made])

        images = self.training / "images"  # the native training's image root: the training data's images folder
        for row in [json.loads(line) for line in manifest.read_text().splitlines()][1:]:
            # the trainer's check (DataModule.image_path): an image may not resolve outside that folder
            self.assertTrue(child(images, row["file_name"]).is_file())
            self.assertFalse((images / row["file_name"]).is_symlink())

    def test_a_later_round_trains_on_every_mined_row_and_every_round_s_synthetic_rows(self):
        self.manifest.write_text("".join(json.dumps(self.pool[1][sample]) + "\n" for sample in ("p1", "p2")))
        rounds = [self.data.captioned(["r2a", "r2b"], "sdg-round-2"), self.data.captioned(["r3a"], "sdg-round-3")]

        manifest, ids = self.with_generated(rounds)

        synthetic = [*rounds[0]["sample_ids"], *rounds[1]["sample_ids"]]
        rows = [json.loads(line)["sample_id"] for line in manifest.read_text().splitlines()]
        self.assertEqual(rows, ["p1", "p2", *synthetic])
        self.assertEqual((len(rows), ids), (11, synthetic))

    def test_a_synthetic_file_that_would_replace_a_training_file_is_refused(self):
        (self.training / "images" / "sdg-round-2").mkdir()
        (self.training / "images" / "sdg-round-2" / "g1.jpg").write_text("a training image")

        with self.assertRaisesRegex(ValueError, "would replace"):
            self.with_generated([self.data.captioned(["g1"], "sdg-round-2")])

    def test_two_sets_with_the_same_image_file_are_refused(self):
        rounds = [self.data.captioned(["g1"], "sdg-round-2", "a-"), self.data.captioned(["g1"], "sdg-round-2", "b-")]

        with self.assertRaisesRegex(ValueError, "would replace"):
            self.with_generated(rounds)

    def test_the_provenance_lists_each_set_trained_on(self):
        result = self.data.generated(["g1"], "sdg-i2")

        self.assertEqual(train_op()._generated_provenance([result]),
                         {"generated": [{"dataset": result["dataset"], "count": 1}]})


if __name__ == "__main__":
    unittest.main()
