# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""The model stack's method contracts: each method declares its ``params_model`` and ``defaults`` —
what ``describe()`` reports under ``capabilities.methods`` — and they equal the golden fixtures
(``tests/ops/fixtures/methods/``, captured from the base before the contracts moved here). A
registered skeleton says it is not built (``built: false``). The assertions read the registry rather
than ``describe()`` itself: the session declares ``CONFIG`` for every suite, and a second declaration
of the same models would collide inside ``describe()``.
"""

import json
import unittest
from pathlib import Path

from khai.core.errors import CapabilityError
from khai.op import plugins, registry
from khai_pytorch.ops.methods.quantize.params import MixedPrecision, PtqInt8

FIXTURES = Path(__file__).parent / "fixtures" / "methods"
METHODS = (
    "distill.logit_kd",
    "measure.local_gpu",
    "nas.agentic_edit",
    "nas.catalog_variant",
    "nas.weight_sharing",
    "quantize.mixed_precision",
    "quantize.ptq_fp16",
    "quantize.ptq_int8",
    "quantize.qkd",
)
# registered for their contract, not built: their run fails ``not_implemented``
SKELETONS = (
    "distill.logit_kd",
    "nas.agentic_edit",
    "nas.catalog_variant",
    "nas.weight_sharing",
    "quantize.qkd",
)


def _model_methods():
    """``"<module>.<method>"`` -> the method class, of every method the model stack registers."""
    try:
        return {
            f"{cls.module}.{cls.name}": cls
            for cls in registry.methods()
            if cls.__module__.startswith("khai_pytorch.ops.methods.")
        }
    finally:
        # loading the plug-ins declares their config_package; drop it so the session's CONFIG
        # declaration stays the only one for the config suites that follow
        plugins.reset()


class MethodContractsTests(unittest.TestCase):
    def test_every_model_method_matches_its_fixture(self):
        methods = _model_methods()
        self.assertEqual(set(methods), set(METHODS))
        for key, cls in methods.items():
            with self.subTest(method=key):
                fixture = json.loads((FIXTURES / f"{key}.json").read_text())
                self.assertEqual(cls._contract().model_json_schema(), fixture["schema"])
                self.assertEqual(cls._param_defaults(), fixture["defaults"])

    def test_exactly_the_skeletons_are_described_as_not_built(self):
        methods = _model_methods()
        self.assertEqual({key for key, cls in methods.items() if not cls.contract()["built"]}, set(SKELETONS))
        for key in SKELETONS:
            with self.subTest(method=key), self.assertRaises(CapabilityError) as raised:
                methods[key](dict(methods[key].defaults)).run({}, None)
            self.assertEqual(raised.exception.code, "not_implemented")


class QuantizeParamsTests(unittest.TestCase):
    """The declared quantize params models keep the validators the contracts ran in tao-khai."""

    def test_int8_params_take_several_calibration_algorithms_and_exclusions(self):
        PtqInt8.check({"calibration_samples": 256, "algorithm": "entropy", "exclude": ["*layer_norm*"]})
        PtqInt8.check({"calibration_samples": 256, "algorithm": "percentile", "percentile": 99.99})
        PtqInt8.check({"calibration_samples": 256, "algorithm": "smoothquant", "alpha": 0.5})
        with self.assertRaisesRegex(ValueError, "percentile"):
            PtqInt8.check({"calibration_samples": 256, "algorithm": "percentile"})
        with self.assertRaisesRegex(ValueError, "alpha"):
            PtqInt8.check({"calibration_samples": 256, "algorithm": "max", "alpha": 0.5})
        with self.assertRaises(ValueError):
            PtqInt8.check({"calibration_samples": 256, "algorithm": "awq"})
        MixedPrecision.check({"calibration_samples": 256, "keep_fp16": ["vision_model.head.*"]})
        with self.assertRaisesRegex(ValueError, "keep_fp16 or sensitive_layers"):
            MixedPrecision.check({"calibration_samples": 256})


if __name__ == "__main__":
    unittest.main()
