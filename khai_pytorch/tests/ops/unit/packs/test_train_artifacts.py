# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""TrainOp keeps the trainer's log and resume state as objects and lists them in its result."""

import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace

from support import mgd_fixture_pack

from khai_pytorch.contracts import TrainResult
from khai_pytorch.ops.operations import TrainOp, Trained
from khai_pytorch.ops.runtime import bind


class Objects:
    """Stores files as references named after the file, recording each schema."""

    def __init__(self):
        self.schemas = {}

    def put_file(self, path, schema):
        self.schemas[Path(path).name] = schema
        return {"uri": f"objects/{Path(path).name}", "sha256": "a" * 64, "schema": schema}


def _result(output: Path, files: tuple[str, ...]):
    for name in ("model.pth", *files):
        (output / name).write_bytes(b"x")
    objects = Objects()
    binding = bind({"model": "mask-grounding-dino", "pack": str(mgd_fixture_pack(output)),
                    "config": {"device": "cpu"}, "options": {"binding_digest": "b" * 64}})
    call = SimpleNamespace(output=output, artifacts=objects)
    result = TrainOp(binding)._result(call, Trained(output / "model.pth", ["s1"], {}))
    return result, objects.schemas


class KeptFilesTests(unittest.TestCase):
    def test_the_training_log_and_resume_state_are_stored_and_listed(self):
        with tempfile.TemporaryDirectory() as directory:
            result, schemas = _result(Path(directory), ("training.json", "resume.ckpt"))

        self.assertEqual(set(result["artifacts"]), {"training.json", "resume.ckpt"})
        self.assertEqual((schemas["training.json"], schemas["resume.ckpt"]), ("json.v1", "model-training-state"))
        TrainResult.check(result, "train result")

    def test_a_file_the_trainer_did_not_write_is_left_out(self):
        with tempfile.TemporaryDirectory() as directory:
            result, _ = _result(Path(directory), ("training.json",))

        self.assertEqual(set(result["artifacts"]), {"training.json"})


if __name__ == "__main__":
    unittest.main()
