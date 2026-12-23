# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""TrainOp applies a trial's ``hyperparameters`` as validated config overrides."""

import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from support import mgd_fixture_pack

from khai_pytorch.ops.runtime import bind
from khai_pytorch.ops.operations import TrainOp


def _binding(root):
    return bind({"model": "mask-grounding-dino", "pack": str(mgd_fixture_pack(root)),
                 "config": {"device": "cpu"}, "options": {"binding_digest": "b" * 64}})


class TunedBindingTests(unittest.TestCase):
    def test_trial_values_override_the_binding_config_and_keep_its_fingerprint(self):
        with tempfile.TemporaryDirectory() as directory:
            op = TrainOp(_binding(Path(directory)))
            derived = op._tuned({"hyperparameters": {"train.weight_decay": 0.05}})
            self.assertEqual(derived.config["train"]["weight_decay"], 0.05)
            self.assertEqual((derived.fingerprint, derived.model), (op.binding.fingerprint, op.binding.model))
            self.assertNotEqual(op.binding.config["train"]["weight_decay"], 0.05)  # base binding unchanged

    def test_no_hyperparameters_keeps_the_base_binding(self):
        with tempfile.TemporaryDirectory() as directory:
            op = TrainOp(_binding(Path(directory)))
            self.assertIs(op._tuned({}), op.binding)
            self.assertIs(op._tuned({"hyperparameters": None}), op.binding)

    def test_an_untunable_path_and_a_bad_value_are_rejected(self):
        with tempfile.TemporaryDirectory() as directory:
            op = TrainOp(_binding(Path(directory)))
            for values in ({"train.clip_norm": 0.3}, {"train.weight_decay": -1}, {"no.such": 1}):
                with self.subTest(values=values), self.assertRaises(ValueError):
                    op._tuned({"hyperparameters": values})

    def test_a_manifest_without_a_schema_rejects_tuning(self):
        with tempfile.TemporaryDirectory() as directory:
            op = TrainOp(_binding(Path(directory)))
            with patch.object(op.binding.spec, "manifest", {}), self.assertRaisesRegex(
                ValueError, "config_schema"
            ):
                op._tuned({"hyperparameters": {"train.weight_decay": 0.05}})

    def test_the_native_job_and_provenance_carry_the_tuned_values(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            op = TrainOp(_binding(root))
            io, seen = object(), {}
            candidate = root / "candidate.bin"
            candidate.write_bytes(b"weights")

            def fake_run(binding, io_arg):
                seen["config"] = binding.config

            checkpoint = root / "model.pth"
            checkpoint.write_bytes(b"x")
            with patch.object(TrainOp, "run_native", lambda self, binding, io: fake_run(binding, io)), \
                 patch.object(type(op.binding.spec), "trained_checkpoint", lambda self, binding, output: checkpoint):
                produced = op._train(type("Call", (), {"output": root})(), op._tuned(
                    {"hyperparameters": {"train.weight_decay": 0.05}}), io)
            self.assertEqual(seen["config"]["train"]["weight_decay"], 0.05)
            self.assertIs(produced, checkpoint)
            self.assertEqual(op._tuning({"hyperparameters": {"a": 1}}), {"hyperparameters": {"a": 1}})
            self.assertEqual(op._tuning({}), {})


if __name__ == "__main__":
    unittest.main()
