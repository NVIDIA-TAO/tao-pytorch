# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""The layout decisions (``gear/decisions/layout``) as pure rules: what each returns for the
options and the plan state that change it, through the ``decide`` flow (so the input and the
decision are checked against the registered schemas)."""

import json
import unittest
from pathlib import Path

import yaml
from khai.core.cv.schema.export import CALIBRATED_PRECISIONS
from khai.core.cv.vocab import QuantizedPrecision
from khai.core.errors import KhaiError
from khai.core.validation import validate_json
from khai.op.api import register_gear_decisions
from khai.op.decisions import decide
from khai.op.plugins import Registries
from khai_pytorch.gear.decisions import DECISIONS
from khai_pytorch.gear.decisions.layout import LAYOUTS

GEAR = yaml.safe_load((Path(__file__).resolve().parents[2] / "gear" / "gear.yaml").read_text())
# the run state the mining gear's layouts set, recorded from that gear (fixtures/make_mining_state.py)
MINING_STATE = json.loads((Path(__file__).resolve().parent / "fixtures" / "mining_state.json").read_text())
BINDING = {"model": "toy", "operations": ["train", "evaluate"], "supports_epochs": True}
MINED = {"$from": "i2_mine", "path": [], "else": {"$from": "i1_mine", "path": []}}
SETTLED = {"$from": "i2_route_settings", "path": []}
POINTER = {"slot": "iteration_settings", "step": "i2_route_settings"}
TRAIN_OPTIONS = {"of": "checkpoint", "tuning": None, "data": "selection", "pool": "mining_pool",
                 "validate_on": "proxy", "epochs": None, "overrides": None}
TRAIN_REQUEST = {"schema_version": 1, "checkpoint": {"$slot": {"$option": "of"}},
                 "validation": {"$dataset": {"$option": "validate_on"}},
                 "hyperparameters": {"$slot": {"$option": "tuning"}},
                 "overrides": {"$option": "overrides"}}
GIVES_CANDIDATE = {"candidate": ["checkpoint"]}
HISTORY = [{"$from": f"i{number}_score", "path": ["scores"]} for number in (1, 2, 3)]
QUANTIZE_REQUEST = {"schema_version": 1, "model": {"$binding": "model"}, "pack": {"$binding": "pack"},
                    "config": {"$binding": "config"}, "checkpoint": {"$slot": "student"},
                    "precision": {"$option": "precision"}}
CALIBRATION = {"calibration": {"$dataset": {"$option": "calibrate_on"}},
               "calibration_role": {"$option": "calibrate_on"}}


def _tables():
    tables = Registries()
    register_gear_decisions(tables, DECISIONS)
    return tables.decisions


def laid_out(component, options, state):
    """The layout ``component`` decides for a step with ``options`` on a plan in ``state``."""
    document = {"schema_version": 1, "step_id": "i2_step", "options": options, "state": state}
    result = decide({"component": component, "input": document, "ask": False}, _tables())
    return result["decision"]


def train(state, **options):
    return laid_out("model.train.layout", {**TRAIN_OPTIONS, **options}, {"binding": BINDING, **state})


class TrainLayoutTests(unittest.TestCase):
    def test_a_training_role_is_one_train_job(self):
        layout = train({}, data="training")
        request = {**TRAIN_REQUEST, "training": {"$dataset": {"$option": "data"}}}
        entry = {"component": {"$operation": "train"}, "request": request, "give": GIVES_CANDIDATE}
        self.assertEqual(layout, {"schema_version": 1, "build": [entry], "state": {}})
        self.assertEqual(list(layout["build"][0]["request"]), [*TRAIN_REQUEST, "training"])

    def test_without_a_selection_source_it_trains_on_the_selection_slot(self):
        layout = train({"slots": {"selection": MINED}})
        (entry,) = layout["build"]
        self.assertEqual(entry["request"]["selection"], {"$slot": "selection"})
        self.assertEqual(entry["request"]["pool"], {"$dataset": {"$option": "pool"}})
        self.assertEqual(layout["state"], {})

    def test_it_trains_on_the_slot_the_selection_source_names(self):
        """The gear that mines joins its selections and says where the join is: the train Job
        reads that slot, and the step adds no Job of its own beside it."""
        source = {"slot": "accumulated_selection", "step": "i2_mine_accumulate"}
        layout = train({"selection_source": source, "slots": {"accumulated_selection": MINED}})
        (entry,) = layout["build"]
        self.assertEqual(entry["component"], {"$operation": "train"})
        self.assertEqual(entry["request"]["selection"], {"$slot": "accumulated_selection"})
        self.assertEqual(list(entry["request"]), [*TRAIN_REQUEST, "pool", "selection"])
        self.assertNotIn("id", entry)
        self.assertEqual(layout["state"], {})

    def test_a_null_selection_source_is_no_mined_selection(self):
        layout = train({"selection_source": None, "slots": {"selection": MINED}})
        self.assertEqual(layout["build"][0]["request"]["selection"], {"$slot": "selection"})

    def test_the_step_neither_joins_nor_lists_what_it_trained_on(self):
        """Joining the mined selections and the engine's ``trained`` list are the mining gear's:
        whatever the state holds, the layout is the train Job alone, records nothing and sets
        no state (a ``join`` beside the pair is not read)."""
        states = (
            {},
            {"selection_source": {"slot": "accumulated_selection", "step": "i2_mine_accumulate"}},
            {"selection_source": {"slot": "selection", "step": "i2_mine", "join": "select.accumulated"},
             "accumulated_selection": {"$from": "i1_mine_accumulate", "path": []}},
        )
        for state in states:
            with self.subTest(state=state):
                layout = train(state)
                self.assertEqual(len(layout["build"]), 1)
                self.assertEqual(set(layout["build"][0]), {"component", "request", "give"})
                self.assertEqual(layout["state"], {})
        with self.assertRaises(KhaiError):  # the decision may not set any state
            validate_json({"schema_version": 1, "build": [{"component": "c"}], "state": {"trained": []}},
                          LAYOUTS["model.train.layout"]["output_schema"])

    def test_epochs_are_the_option_or_the_iterations_settled_ones(self):
        def epochs(layout):
            return layout["build"][-1]["request"].get("epochs")

        self.assertIsNone(epochs(train({}, data="training")))
        self.assertEqual(epochs(train({}, data="training", epochs=3)), {"$option": "epochs"})
        slot = {"$slot": "iteration_settings", "path": ["epochs"]}
        self.assertEqual(epochs(train({"iteration_settings": POINTER}, data="training", epochs=3)), slot)
        elsewhere = {"iteration_settings": {"slot": "settled", "step": "i2_settle"}}
        self.assertEqual(epochs(train(elsewhere, data="training", epochs=3)), {"$slot": "settled", "path": ["epochs"]})
        state = {"slots": {"iteration_settings": SETTLED}}
        self.assertEqual(epochs(train(state, data="training", epochs=3)), slot)
        self.assertEqual(epochs(train({"iteration_settings": None, **state}, data="training", epochs=3)), slot)
        self.assertIsNone(epochs(train({"iteration_settings": POINTER}, data="training")))

    def test_the_settled_settings_are_a_pointer_to_a_slot_that_links_a_whole_result(self):
        """The state is where the settings are, never the link itself; the slot it names must
        link a step's whole result, since the request reads its ``epochs``."""
        for link in (SETTLED, {"$from": "i2_route_settings"}, {"slot": ""}, "iteration_settings"):
            with self.subTest(link=link), self.assertRaises(KhaiError):
                train({"iteration_settings": link}, data="training", epochs=3)
        partial = {"slots": {"iteration_settings": {"$from": "i2_route_settings", "path": ["configuration"]}}}
        for state in (partial, {"iteration_settings": POINTER, **partial}):
            with self.subTest(state=state), self.assertRaises(KhaiError) as raised:
                train(state, data="training", epochs=3)
            self.assertEqual(raised.exception.code, "invalid_workflow")
            self.assertIn("slot iteration_settings must link a step's whole result", str(raised.exception))

    def test_it_accepts_the_state_the_mining_gears_layouts_set(self):
        """What ``data.route.layout`` and ``data.mine.layout`` return as ``state`` (recorded from
        the data gear, which this repository does not import) is state the train layout takes:
        the epochs are read through the slot the settings pointer names, the selection from the
        slot the selection source names."""
        route, mine = MINING_STATE["layouts"]
        self.assertEqual([entry["component"] for entry in MINING_STATE["layouts"]],
                         ["data.route.layout", "data.mine.layout"])
        self.assertEqual(route["state"], {"iteration_settings": POINTER})
        slots = {route["state"]["iteration_settings"]["slot"]: SETTLED,
                 mine["state"]["selection_source"]["slot"]: MINED}
        (entry,) = train({**route["state"], **mine["state"], "slots": slots}, epochs=3)["build"]
        self.assertEqual(entry["request"]["epochs"], {"$slot": "iteration_settings", "path": ["epochs"]})
        self.assertEqual(entry["request"]["selection"], {"$slot": "accumulated_selection"})
        (entry,) = train(route["state"], data="training", epochs=3)["build"]
        self.assertEqual(entry["request"]["epochs"], {"$slot": "iteration_settings", "path": ["epochs"]})

    def test_a_model_that_cannot_train_as_configured_is_refused(self):
        cases = (
            ({**BINDING, "operations": ["evaluate"]}, {}, "invalid_workflow", "does not implement train"),
            ({**BINDING, "supports_epochs": False}, {"epochs": 2}, "invalid_settings", "per-experiment epochs"),
        )
        for binding, options, code, message in cases:
            with self.subTest(code=code), self.assertRaises(KhaiError) as raised:
                train({"binding": binding}, data="training", **options)
            self.assertEqual(raised.exception.code, code)
            self.assertIn(message, str(raised.exception))
        train({"binding": {**BINDING, "supports_epochs": False}}, data="training")


class StudentLayoutTests(unittest.TestCase):
    def search(self, state, **space):
        options = {"space": {"method": "catalog", **space}, "candidates": 4, "strategy": "rule"}
        return laid_out("model.search_student.layout", options, {"defaults": {"student_id_chars": 48}, **state})

    def test_search_student_is_the_searchs_job_on_the_history_so_far(self):
        first, later = self.search({}), self.search({"search_history": HISTORY[:2]})
        (entry,) = first["build"]
        self.assertEqual(entry["component"], "student.search")
        self.assertEqual(entry["give"], {"students": ["students"]})
        self.assertEqual(entry["request"]["history"], [])  # an unset history is sent as no rounds
        self.assertEqual(entry["request"]["id_chars"], 48)
        self.assertEqual(later["build"][0]["request"]["history"], {"$state": "search_history"})
        self.assertNotIn("family", entry["request"])
        self.assertEqual(first["state"], {})

    def test_search_student_sends_the_teachers_family_the_binding_carries(self):
        layout = self.search({"binding": {"family": ["teacher-s", "teacher-m"]}})
        self.assertEqual(layout["build"][0]["request"]["family"], ["teacher-s", "teacher-m"])

    def test_search_student_checks_the_method_before_it_lays_anything_out(self):
        cases = (({"method": "weight_sharing"}, "experimental_space"),
                 ({"method": "agentic", "experimental": True}, "not_implemented"))
        for space, code in cases:
            with self.subTest(space=space), self.assertRaises(KhaiError) as raised:
                self.search({}, **space)
            self.assertEqual(raised.exception.code, code)

    def test_student_eval_records_a_search_rounds_scores_only(self):
        deployment = {"device": "orin", "runtime": "trt"}
        for of, recorded in (("students", {"search_history": ["scores"]}), ("student", None)):
            options = {"of": of, "role": "proxy", "deployment": deployment}
            (entry,) = laid_out("model.student_eval.layout", options, {})["build"]
            self.assertEqual(entry["component"], "student.evaluate")
            self.assertEqual(entry.get("record"), recorded)
            self.assertEqual(entry["request"][of], {"$slot": of})
            self.assertEqual(entry["give"], {"scores": ["scores"]})
            keys = ["schema_version", "model", of, "dataset", "dataset_role", "deployment", "kpi", "scoring"]
            self.assertEqual(list(entry["request"]), keys)

    def test_keep_pareto_sends_the_history_without_its_last_round(self):
        def earlier(history):
            layout = laid_out("model.keep_pareto.layout", {"patience": 1}, {"search_history": history})
            return layout["build"][0]["request"]["history"]

        self.assertEqual(earlier(None), [])
        self.assertEqual(earlier(HISTORY[:1]), [])
        self.assertEqual(earlier(HISTORY), [{"$state": "search_history", "path": [0]},
                                            {"$state": "search_history", "path": [1]}])
        (entry,) = laid_out("model.keep_pareto.layout", {"patience": 1}, {})["build"]
        self.assertEqual(entry["stop_if"], [{"path": ["improved"], "equals": False, "cause": "pareto_converged"}])
        self.assertEqual(entry["give"], {"student": ["student"]})


class QuantizeLayoutTests(unittest.TestCase):
    def quantize(self, precision, **options):
        return laid_out("model.quantize.layout", {"precision": precision, "calibrate_on": "proxy", **options}, {})

    def test_a_precision_that_calibrates_names_its_calibration_and_fp16_does_not(self):
        """The calibrating precisions are tao-khai's (``QuantizeRequest`` refuses a request
        that names a calibration for another precision, or none for one of them)."""
        self.assertEqual(set(CALIBRATED_PRECISIONS), {"int8", "fp8"})
        self.assertEqual(set(QuantizedPrecision.values()), {"int8", "fp8", "fp16"})
        for precision in QuantizedPrecision.values():
            with self.subTest(precision=precision):
                layout = self.quantize(precision)
                (entry,) = layout["build"]
                calibration = CALIBRATION if precision in CALIBRATED_PRECISIONS else {}
                self.assertEqual(entry["request"], {**QUANTIZE_REQUEST, **calibration})
                self.assertEqual(list(entry["request"]), [*QUANTIZE_REQUEST, *calibration])
                self.assertEqual(entry["component"], "student.quantize")
                self.assertEqual(entry["give"], {"student": ["checkpoint"]})
                self.assertEqual(set(entry), {"component", "request", "give"})
                self.assertEqual(layout["state"], {})

    def test_the_role_and_the_plan_state_do_not_change_the_list(self):
        """The list names the role by reference, so every ``calibrate_on`` gives the same one."""
        for precision in QuantizedPrecision.values():
            given = self.quantize(precision, calibrate_on="calibration")
            self.assertEqual(given, self.quantize(precision))
            rich = {"round": 2, "search_history": HISTORY, "slots": {"student": {"$from": "pareto", "path": []}}}
            options = {"precision": precision, "calibrate_on": "proxy"}
            self.assertEqual(laid_out("model.quantize.layout", options, rich), given)

    def test_a_precision_the_step_does_not_know_is_refused(self):
        for precision in ("fp32", "int4", None, ""):
            with self.subTest(precision=precision), self.assertRaises(KhaiError):
                self.quantize(precision)
        with self.assertRaises(KhaiError):
            laid_out("model.quantize.layout", {"calibrate_on": "proxy"}, {})


class LayoutContractTests(unittest.TestCase):
    def test_a_layout_never_asks_and_requires_only_what_it_reads(self):
        """Each layout answers with ``ask`` true as with false, accepts state it does not read
        and refuses an input without what it reads."""
        extra = {"round": 2, "rounds": 3, "part": "round", "kpi": {}, "trained": [], "kept": [], "steps": []}
        options = {"model.train.layout": {**TRAIN_OPTIONS, "data": "training"},
                   "model.search_student.layout": {"space": {"method": "catalog"}},
                   "model.student_eval.layout": {"of": "students"},
                   "model.keep_pareto.layout": {},
                   "model.quantize.layout": {"precision": "fp16"}}
        state = {"binding": BINDING, "defaults": {"student_id_chars": 48}, **extra}
        self.assertEqual(set(options), set(LAYOUTS))
        for component, given in options.items():
            document = {"schema_version": 1, "step_id": "step", "options": given, "state": state}
            with self.subTest(component=component):
                asked = decide({"component": component, "input": document, "ask": True}, _tables())
                self.assertEqual(set(asked), {"decision", "reason"})
                validate_json(document, LAYOUTS[component]["input_schema"])
                with self.assertRaises(ValueError):
                    validate_json({**document, "step_id": ""}, LAYOUTS[component]["input_schema"])

    def test_no_layout_sets_state_through_its_decision(self):
        """The student steps read ``search_history``, which ``gear.yaml`` declares, and grow it
        with an entry's ``record``; ``train`` is part of no gear and only reads the mining
        gear's state."""
        self.assertEqual(GEAR["state"], ["search_history"])
        for component in LAYOUTS:
            self.assertEqual(LAYOUTS[component]["output_schema"]["properties"]["state"]["properties"], {})


if __name__ == "__main__":
    unittest.main()
