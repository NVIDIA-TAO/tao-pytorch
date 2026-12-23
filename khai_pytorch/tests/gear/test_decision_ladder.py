# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""The fit ladder (``gear/decisions/ladder``) as pure rules: the rung recommendation, the bound on
an answer and where a student starts — the cases of tao-khai's ``test_cv_gear_model_rules`` — and
the two decisions (``decide.fit.next-action``, ``decide.fit.student-precision``) around them."""
import unittest

from khai.core.errors import KhaiError
from khai.core.validation import validate_json
from khai.op.decisions import DecisionCall
from khai_pytorch.gear.decisions.ladder import (
    ADVICE_SCHEMA,
    NEXT_ACTION_INPUT,
    PRECISION_INPUT,
    Ladder,
    decide_next_action,
    decide_student_precision,
    first_rung,
    recommend,
)
from khai_pytorch.gear.decisions.ladder import bound as bound_fit
from khai_pytorch.gear.names import FitAction

TASK_KPI = {
    "objectives": [{"task": "t", "metric": "m", "direction": "maximize", "target": 0.5}],
    "guards": [{"task": "system", "metric": "latency_ms", "max": 40}],
}


def rung(action, m, latency):
    return {"action": action, "metrics": {"m": m}, "measured": {"latency_ms": latency}}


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


class NextActionDecisionTests(unittest.TestCase):
    """``decide.fit.next-action``: the recommendation, the question, the bound answer."""

    HISTORY = (rung("fp16", 0.9, 60),)

    def request(self, **changes):
        return {"history": list(self.HISTORY), "kpi": TASK_KPI, **changes}

    def test_without_asking_the_decision_is_the_recommendation(self):
        validate_json(self.request(), NEXT_ACTION_INPUT)
        result = decide_next_action(DecisionCall(self.request(), None, ask=False))
        self.assertEqual(result, {"decision": {"schema_version": 1, "action": "int8"},
                                  "reason": "the next allowed rung after fp16"})
        validate_json(result["decision"], ADVICE_SCHEMA)
        first = decide_next_action(DecisionCall(self.request(history=[]), None, ask=False))
        self.assertEqual(first["decision"]["action"], "fp16")

    def test_the_inputs_allowed_actions_are_the_plans(self):
        allowed = self.request(allowed=["fp16", "qkd", "stop"])
        validate_json(allowed, NEXT_ACTION_INPUT)
        result = decide_next_action(DecisionCall(allowed, None, ask=False))
        self.assertEqual(result["decision"]["action"], "qkd")
        with self.assertRaises(ValueError):
            validate_json(self.request(allowed=["fp8"]), NEXT_ACTION_INPUT)

    def test_asking_parks_with_the_open_actions_and_the_recommendation(self):
        ask = decide_next_action(DecisionCall(self.request(), None, ask=True))["pending"]
        self.assertEqual(ask["point"], "next_fit_action")
        self.assertIn("fp16", ask["question"])
        self.assertEqual(ask["answer_schema"]["properties"]["action"],
                         {"enum": ["int8", "mixed_precision", "qkd", "student", "stop"]})
        self.assertEqual(ask["recommendation"], {"schema_version": 1, "action": "int8",
                                                 "rationale": "the next allowed rung after fp16"})
        validate_json(ask["recommendation"], ask["answer_schema"])
        with self.assertRaises(ValueError):     # a rung already measured is not an answer
            validate_json({"schema_version": 1, "action": "fp16"}, ask["answer_schema"])
        self.assertEqual(ask["context"], {"history": list(self.HISTORY)})

    def test_an_answer_is_bound_to_the_plan_and_the_measured_rungs(self):
        answer = {"schema_version": 1, "action": "qkd", "rationale": "INT8 will lose too much"}
        result = decide_next_action(DecisionCall(self.request(), answer, ask=True))
        self.assertEqual(result, {"decision": {"schema_version": 1, "action": "qkd"},
                                  "reason": "INT8 will lose too much"})
        with self.assertRaises(KhaiError) as caught:
            decide_next_action(DecisionCall(self.request(), {"schema_version": 1, "action": "fp16"}, ask=True))
        self.assertEqual(caught.exception.code, "invalid_arguments")


class StudentPrecisionDecisionTests(unittest.TestCase):
    """``decide.fit.student-precision``: the workflow's ``qkd`` setting, the question, the answer."""

    def test_without_asking_the_workflows_setting_picks_the_rung(self):
        for qkd, action in ((False, "fp16"), (True, "qkd")):
            validate_json({"qkd": qkd}, PRECISION_INPUT)
            result = decide_student_precision(DecisionCall({"qkd": qkd}, None, ask=False))
            self.assertEqual(result["decision"], {"schema_version": 1, "action": action})
            validate_json(result["decision"], ADVICE_SCHEMA)
        self.assertEqual(result["reason"], "student precision: quantization-aware distillation")

    def test_asking_parks_with_the_setting_as_the_recommendation(self):
        ask = decide_student_precision(DecisionCall({"qkd": True}, None, ask=True))["pending"]
        self.assertEqual(ask["point"], "student_precision")
        self.assertEqual(ask["recommendation"], {"schema_version": 1, "qkd": True})
        validate_json(ask["recommendation"], ask["answer_schema"])
        self.assertEqual(ask["context"]["allowed"], list(FitAction.values()))

    def test_an_answer_outside_the_plans_actions_is_refused(self):
        answer = {"schema_version": 1, "qkd": False}
        result = decide_student_precision(DecisionCall({"qkd": True}, answer, ask=True))
        self.assertEqual(result, {"decision": {"schema_version": 1, "action": "fp16"},
                                  "reason": "student precision: FP"})
        fp_only = {"qkd": False, "allowed": ["fp16", "stop"]}
        with self.assertRaises(KhaiError):
            decide_student_precision(DecisionCall(fp_only, {"schema_version": 1, "qkd": True}, ask=True))


if __name__ == "__main__":
    unittest.main()
