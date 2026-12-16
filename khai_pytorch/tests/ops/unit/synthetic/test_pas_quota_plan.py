# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""The PAS quota plan made from a round's chosen causes, checked against the pas-sdg run's own validator."""
import importlib.util
import json
import unittest
from pathlib import Path

from khai_pytorch.ops.methods.synthetic import pas_quota_plan as quota

SKILL = Path(quota.__file__).resolve().parents[3] / "skills" / "pas-sdg"
TOP_TYPES = {"shirt", "sweater", "cropped jacket", "t shirt", "robe", "dress", "hoodie"}


def causes(*names):
    """The routing choice's causes: one ledger id per failure group, in order."""
    return [{"cause": f"RC-{number:02d}", "name": name, "failures": 3} for number, name in enumerate(names, 1)]


class SlotTests(unittest.TestCase):
    def test_each_attribute_goes_to_the_slot_the_planner_makes_it_in(self):
        result = quota.quota_plan_of(causes(
            "top outer type=shirt", "bottom type=dress", "top outer color=beige", "bottom color=grey",
            "shoe type=sandals", "shoe color=brown", "accessory=gray backpack", "accessory=black hat"),
            name="khai-i2", milestone=10, count=4, top_types=TOP_TYPES)

        slots = {target["name"]: target["slot"] for target in result["targets"]}
        self.assertEqual(slots, {"top outer type=shirt": "A", "bottom type=dress": "A", "top outer color=beige": "A+",
                                 "bottom color=grey": "B", "shoe type=sandals": "C", "shoe color=brown": "C",
                                 "accessory=gray backpack": "D", "accessory=black hat": "D"})
        self.assertEqual(result["unsupported"], [])

    def test_the_plan_has_the_jobs_numbers_and_the_causes_as_notes(self):
        plan = quota.quota_plan_of(causes("shoe color=white"), name="khai-i2", milestone=10, count=4,
                                   top_types=TOP_TYPES)["quota_plan"]

        self.assertEqual((plan["schema_version"], plan["milestone"], plan["name"]), ("1.0", 10, "khai-i2"))
        self.assertEqual(plan["targets"], [{"weak_attribute": "shoe color", "target": "white", "slot": "C", "count": 4,
                                            "note": "RC-01: shoe color=white"}])

    def test_a_group_named_twice_is_one_target(self):
        result = quota.quota_plan_of(causes("shoe color=white", "shoe color=white"), name="khai-i2", milestone=10,
                                     count=4, top_types=TOP_TYPES)

        self.assertEqual([target["cause"] for target in result["targets"]], ["RC-01"])
        self.assertEqual(len(result["quota_plan"]["targets"]), 1)


class UnsupportedTests(unittest.TestCase):
    def test_causes_the_planner_cannot_make_are_listed_with_a_reason_not_dropped(self):
        result = quota.quota_plan_of(causes(
            "top outer color=camouflage", "bottom type=leggings", "bottom color=camouflage", "top outer color=grey",
            "accessory=red scarf", "accessory=white hat", "viewpoint=back", "shoe color=white"),
            name="khai-i2", milestone=10, count=4, top_types=TOP_TYPES)

        self.assertEqual([u["name"] for u in result["unsupported"]],
                         ["top outer color=camouflage", "bottom type=leggings", "bottom color=camouflage",
                          "top outer color=grey", "accessory=red scarf", "accessory=white hat", "viewpoint=back"])
        self.assertTrue(all(u["reason"] and u["cause"] for u in result["unsupported"]))
        self.assertEqual([target["name"] for target in result["targets"]], ["shoe color=white"])

    def test_without_a_supported_cause_there_is_no_plan(self):
        result = quota.quota_plan_of(causes("bottom type=leggings"), name="khai-i2", milestone=10, count=4,
                                     top_types=TOP_TYPES)

        self.assertIsNone(result["quota_plan"])
        self.assertEqual(len(result["unsupported"]), 1)

    def test_a_top_type_the_planner_does_not_know_is_unsupported(self):
        result = quota.quota_plan_of(causes("top outer type=cape"), name="khai-i2", milestone=10, count=4,
                                     top_types=TOP_TYPES)

        self.assertEqual(len(result["unsupported"]), 1)

    def test_excluded_targets_are_listed_apart_and_left_out_of_the_plan(self):
        result = quota.quota_plan_of(causes("bottom type=dress", "top outer type=cropped jacket", "shoe color=white"),
                                     name="khai-i2", milestone=10, count=4, top_types=TOP_TYPES,
                                     exclude=["dress", "cropped jacket"])

        self.assertEqual([e["name"] for e in result["excluded"]], ["bottom type=dress", "top outer type=cropped jacket"])
        self.assertEqual([target["target"] for target in result["quota_plan"]["targets"]], ["white"])


class ParamTests(unittest.TestCase):
    def test_milestone_and_count_must_be_positive_integers_and_count_within_the_milestone(self):
        for milestone, count in ((0, 1), (10, 0), (10, 11), (10.0, 2), (True, 1), (10, "4")):
            with self.assertRaises(ValueError, msg=(milestone, count)):
                quota.quota_plan_of(causes("shoe color=white"), name="khai-i2", milestone=milestone, count=count,
                                    top_types=TOP_TYPES)

    def test_beige_top_and_dress_quotas_together_cannot_exceed_the_images(self):
        with self.assertRaises(ValueError):
            quota.quota_plan_of(causes("top outer color=beige", "bottom type=dress"), name="khai-i2", milestone=10,
                                count=6, top_types=TOP_TYPES)


class RunValidatorTests(unittest.TestCase):
    """The plan the module makes is the one the pas-sdg run accepts."""

    @classmethod
    def setUpClass(cls):
        spec = importlib.util.spec_from_file_location("pas_sdg_run_skill", SKILL / "scripts" / "run_skill.py")
        cls.run_skill = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(cls.run_skill)
        cls.natural = json.loads((SKILL / "scripts" / "sdg_v2_assets" / "natural_dist.json").read_text())
        cls.top_types = {key.split("|")[0] for key in cls.natural["top"]}

    def test_every_target_the_module_makes_passes_the_runs_validator(self):
        names = ["top outer type=shirt", "top outer type=t shirt", "top outer type=robe", "bottom type=dress",
                 "top outer color=beige", "bottom color=grey", "bottom color=beige", "shoe type=sandals",
                 "shoe color=grey", "shoe color=black", "accessory=gray backpack", "accessory=red bag",
                 "accessory=black glasses", "accessory=black hat"]
        result = quota.quota_plan_of(causes(*names), name="khai-i2", milestone=20, count=5, top_types=self.top_types)

        self.assertEqual(result["unsupported"], [])
        self.run_skill.validate_plan(result["quota_plan"], self.natural)   # SystemExit if the run would refuse it
        self.run_skill.build_quotas(result["quota_plan"], json.loads(
            (SKILL / "configs" / "domains" / "nv_pas_cctv.json").read_text()))

    def test_what_the_module_refuses_the_runs_validator_refuses_too(self):
        refused = [("top outer color", "camouflage", "A+"), ("bottom type", "leggings", "A"),
                   ("bottom color", "camouflage", "B"), ("top outer color", "grey", "A+"),
                   ("accessory", "red scarf", "D"), ("accessory", "white hat", "D"), ("top outer type", "cape", "A")]
        for attribute, value, slot in refused:
            self.assertIsNotNone(quota.unsupported_reason(attribute, value, self.top_types), (attribute, value))
            plan = {"schema_version": "1.0", "milestone": 10,
                    "targets": [{"weak_attribute": attribute, "target": value, "slot": slot, "count": 2}]}
            with self.assertRaises(SystemExit, msg=(attribute, value)):
                self.run_skill.validate_plan(plan, self.natural)

    def test_the_plan_validates_against_the_schema_when_jsonschema_is_installed(self):
        try:
            import jsonschema  # noqa: PLC0415  (optional)
        except ImportError:
            self.skipTest("jsonschema is not installed")
        plan = quota.quota_plan_of(causes("shoe color=white", "accessory=black hat"), name="khai-i2", milestone=10,
                                   count=4, top_types=self.top_types)["quota_plan"]
        jsonschema.validate(plan, json.loads((SKILL / "references" / "quota_plan.schema.json").read_text()))


if __name__ == "__main__":
    unittest.main()
