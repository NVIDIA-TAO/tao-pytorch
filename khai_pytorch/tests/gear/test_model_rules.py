# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""The model gear's PyTorch-side rules: the ladder's rung recommendation, the NAS controller's
proposals/picks/report and the step builders' catalog coverage — classes carried over from the
harness's test_cv_runner_model_gear unchanged (helpers this file needs are the ones it uses)."""
import tempfile
import unittest
from unittest import mock

from khai.core.cv.defaults import load as load_defaults
from khai.core.cv.schema import DECISION_POINTS, ComponentSchemas
from khai.core.cv.vocab import Answerer, DecisionPoint, FitAction, Slot, StopCause
from khai.core.errors import KhaiError

from khai.harness.cv.registries.workflows import WorkflowRegistry, default_workflows, load_workflow
from khai.harness.cv.runner import ComponentDescriptor, ComponentRegistry, build, output_of
from khai.harness.cv.runner import gears
from khai.harness.cv.runner.gears import BoundRunner, RunInputs, StepPlan
from khai.harness.cv.runner.gears.common.decisions import Check, KpiChecker, Progress, bound
from khai.harness.cv.runner.gears.common.decisions.checker import CHECKER, resolve_kpi
from khai.harness.cv.runner.results import ResultScope, run_result, usage_by_part
from khai.harness.cv.runner.run_spec import run_graph

from khai_pytorch.gear.decisions.ladder import Ladder, first_rung, recommend
from khai_pytorch.gear.decisions.ladder import bound as bound_fit
from khai_pytorch.gear.decisions.nas import Search, choose, family_members, pareto_front, propose, search_report
from khai_pytorch.gear.decisions.nas.components import select_pareto

TASK_KPI = {
    "objectives": [{"task": "t", "metric": "m", "direction": "maximize", "target": 0.5}],
    "guards": [{"task": "system", "metric": "latency_ms", "max": 40}],
}
DEPLOYMENT = {"device": "orin", "runtime": "trt"}
KPI = TASK_KPI
UNBUILT = ("augment", "generate", "auto_label", "verify")
LOCAL_OVERRIDES = {"execution": {"poll_s": 0.02}, "runner": {"engine": {"process_poll_s": 0.02}}}


def student(sid, m, latency):
    return {
        "id": sid,
        "metrics": {"t": {"m": m}},
        "measured": {"latency_ms": latency},
        "checkpoint": {"id": sid},
    }


def toy_plan():
    """A plan with a stand-in binding: enough for builders that only read slots, the KPI and options."""
    return StepPlan(
        None,
        mock.Mock(model="teacher"),
        checkpoint={"id": "teacher"},
        datasets={},
        kpi=TASK_KPI,
        scoring=None,
        snapshots={},
        answerer=Answerer.POLICY,
        defaults=load_defaults(LOCAL_OVERRIDES),
        part="round",
    )


def checked(metric, deployment=DEPLOYMENT, progress=Progress(1, 3)):
    return Check(TASK_KPI, {"m": metric}, deployment, progress)


def rung(action, m, latency):
    return {"action": action, "metrics": {"m": m}, "measured": {"latency_ms": latency}}


def local_defaults():
    """The CV defaults for local Jobs (``LOCAL_OVERRIDES``)."""
    return load_defaults(LOCAL_OVERRIDES)


class LadderTests(unittest.TestCase):
    LADDER = Ladder(TASK_KPI)

    def test_the_coded_recommendation(self):
        self.assertEqual(recommend([], self.LADDER).action, FitAction.FP16)  # cheapest first
        # FP16 misses the KPI
        self.assertEqual(recommend([rung("fp16", 0.4, 30)], self.LADDER).action, FitAction.STOP)
        self.assertEqual(recommend([rung("fp16", 0.9, 60)], self.LADDER).action, FitAction.INT8)
        int8_slow = [rung("fp16", 0.9, 60), rung("int8", 0.9, 45)]
        # INT8 is the speed floor
        self.assertEqual(recommend(int8_slow, self.LADDER).action, FitAction.STUDENT)
        # Every limit holds
        self.assertEqual(recommend([rung("fp16", 0.9, 30)], self.LADDER).action, FitAction.STOP)
        int8_lossy = [rung("fp16", 0.9, 60), rung("int8", 0.4, 20)]
        self.assertEqual(recommend(int8_lossy, self.LADDER).action, FitAction.MIXED_PRECISION)
        # The ladder is exhausted
        self.assertEqual(
            recommend(
                [*int8_lossy, rung("mixed_precision", 0.45, 25), rung("qkd", 0.45, 22)], self.LADDER
            ).action,
            FitAction.STUDENT,
        )

    def test_the_plans_allowed_actions_are_respected(self):
        no_mixed = Ladder(
            TASK_KPI, (FitAction.FP16, FitAction.INT8, FitAction.QKD, FitAction.STUDENT, FitAction.STOP)
        )
        self.assertEqual(
            recommend([rung("fp16", 0.9, 60), rung("int8", 0.4, 20)], no_mixed).action, FitAction.QKD
        )
        no_student = Ladder(TASK_KPI, (FitAction.FP16, FitAction.INT8, FitAction.STOP))
        self.assertEqual(
            recommend([rung("fp16", 0.9, 60), rung("int8", 0.9, 45)], no_student).action, FitAction.STOP
        )
        self.assertEqual(
            recommend([], Ladder(TASK_KPI, (FitAction.INT8, FitAction.STOP))).action, FitAction.INT8
        )

    def test_an_answer_may_skip_a_rung_never_repeat_one(self):
        history, answer = [rung("fp16", 0.9, 60)], {"schema_version": 1}
        self.assertEqual(
            bound_fit(history, self.LADDER, {**answer, "action": "qkd"}).action, FitAction.QKD
        )
        self.assertEqual(
            bound_fit(history, self.LADDER, {**answer, "action": "stop"}).action, FitAction.STOP
        )
        no_qkd = Ladder(TASK_KPI, (FitAction.FP16, FitAction.INT8, FitAction.STOP))
        for ladder, action in ((self.LADDER, "fp16"), (no_qkd, "qkd")):
            with self.subTest(action=action), self.assertRaises(KhaiError) as caught:
                bound_fit(history, ladder, {**answer, "action": action})
            self.assertEqual(caught.exception.code, "invalid_arguments")

    def test_student_precision_picks_where_a_student_starts(self):
        self.assertEqual(
            first_rung({"schema_version": 1, "qkd": False}, self.LADDER).action, FitAction.FP16
        )
        self.assertEqual(
            first_rung({"schema_version": 1, "qkd": True}, self.LADDER).action, FitAction.QKD
        )
        with self.assertRaises(KhaiError):
            first_rung(
                {"schema_version": 1, "qkd": True}, Ladder(TASK_KPI, (FitAction.FP16, FitAction.STOP))
            )
class SearchTests(unittest.TestCase):
    MANIFESTS = {
        "t": {"id": "teacher", "family": "fam", "variants": ["teacher-s", "teacher-m"]},
        "o": {"id": "other", "family": "fam"},
        "f": {"id": "far", "family": "else"},
    }

    def test_catalog_walks_the_candidates_without_repeating(self):
        request = {
            "strategy": "rule",
            "model": "teacher",
            "space": {"method": "catalog", "candidates": ["a", "b", "c"]},
            "candidates": 2,
            "id_chars": 60,
        }
        first = propose(request, [])
        second = propose(request, [s["id"] for s in first])
        self.assertEqual([s["spec"]["variant"] for s in first + second], ["a", "b", "c"])

    def test_catalog_defaults_to_the_teachers_family_from_the_manifests(self):
        with mock.patch(
            "khai_pytorch.gear.decisions.nas.space.model_manifests",
            return_value=self.MANIFESTS,
        ):
            self.assertEqual(family_members("teacher"), ["teacher-s", "teacher-m", "other"])
            proposed = propose(
                {
                    "strategy": "rule",
                    "model": "teacher",
                    "space": {"method": "catalog"},
                    "candidates": 4,
                    "id_chars": 60,
                },
                [],
            )
            self.assertEqual(
                [s["spec"]["variant"] for s in proposed], ["teacher-s", "teacher-m", "other"]
            )
            with self.assertRaises(KhaiError) as caught:
                propose(
                    {
                        "strategy": "rule",
                        "model": "unknown",
                        "space": {"method": "catalog"},
                        "candidates": 1,
                        "id_chars": 60,
                    },
                    [],
                )
            self.assertEqual(caught.exception.code, "invalid_space")

    def test_experimental_methods_need_the_opt_in_and_guided_strategies_are_not_built(self):
        for space, code in (
            ({"method": "weight_sharing"}, "experimental_space"),
            ({"method": "agentic"}, "experimental_space"),
            ({"method": "agentic", "experimental": True}, "not_implemented"),
        ):
            with self.subTest(space=space), self.assertRaises(KhaiError) as caught:
                propose({"strategy": "rule", "model": "teacher", "space": space, "candidates": 1}, [])
            self.assertEqual(caught.exception.code, code)
        with self.assertRaises(KhaiError):
            propose(
                {
                    "strategy": "astra_direct",
                    "model": "teacher",
                    "space": {"method": "catalog", "candidates": ["a"]},
                    "candidates": 1,
                    "id_chars": 60,
                },
                [],
            )

    def test_guards_come_first_then_the_kpi_and_the_front_stops_improving(self):
        scores = [student("fast", 0.60, 20), student("good", 0.70, 35), student("best_slow", 0.80, 90)]
        self.assertEqual(choose(scores, KPI)["id"], "good")  # best_slow breaks the latency guard
        self.assertEqual(pareto_front(scores, KPI), ["fast", "good"])
        first = select_pareto({"scores": scores, "history": [], "kpi": KPI, "patience": 1})
        self.assertTrue(first["improved"] and first["guards_hold"])
        self.assertNotIn("shortfall", first)
        again = select_pareto(
            {"scores": [student("worse", 0.50, 30)], "history": [scores], "kpi": KPI, "patience": 1}
        )
        self.assertFalse(again["improved"])  # -> pareto_converged ends the search
        self.assertEqual(again["chosen"], "good")
        short = select_pareto(
            {"scores": [student("slow", 0.9, 90)], "history": [], "kpi": KPI, "patience": 1}
        )
        # Nothing fits: the coded student_shortfall
        self.assertEqual(short["shortfall"]["action"], "stop_with_best")
class ReportTests(unittest.TestCase):
    def test_the_search_report_and_per_part_usage(self):
        teacher = {"uri": "file:///t", "sha256": "a" * 64, "schema": "model-checkpoint"}
        rounds = [
            [student("fast", 0.60, 20), student("good", 0.70, 35)],
            [student("best_slow", 0.80, 90)],
        ]
        for item in rounds[0] + rounds[1]:
            item["spec"] = {"variant": item["id"]}
            item.pop("checkpoint")
        search = Search(
            "run_1", teacher, DEPLOYMENT, "rule", {"method": "catalog"}, KPI, "pareto_converged"
        )
        document = search_report(search, rounds, chosen="good")
        self.assertEqual(document["front"], ["fast", "good"])
        self.assertEqual([s["round"] for s in document["students"]], [1, 1, 2])
        run = {
            "graph": {
                "steps": [
                    {"id": "a", "part": "baseline"},
                    {"id": "b", "part": "round"},
                    {"id": "c", "part": "round"},
                ]
            },
            "steps": {
                "a": {"status": "completed", "duration_seconds": 2.5},
                "b": {"status": "skipped"},
                "c": {"status": "pending"},
            },
        }
        self.assertEqual(
            usage_by_part(run, local_defaults()),
            {
                "baseline": {"seconds": 2.5, "completed": 1, "skipped": 0, "failed": 0},
                "round": {"seconds": 0.0, "completed": 0, "skipped": 1, "failed": 0},
            },
        )

    def test_every_decision_point_is_a_contract_with_a_coded_default(self):
        self.assertEqual(set(DECISION_POINTS), set(DecisionPoint))
        DECISION_POINTS["pareto_pick"].check(
            {"schema_version": 1, "chosen": "good", "rationale": "fastest that holds"}
        )
        with self.assertRaises(ValueError):
            DECISION_POINTS["students"].check({"schema_version": 1, "students": []})
