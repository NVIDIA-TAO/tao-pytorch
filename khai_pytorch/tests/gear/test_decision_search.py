# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""The student search (``gear/decisions/nas``) as pure rules: the controller's proposals and the
Pareto pick — the cases of tao-khai's ``test_cv_gear_model_rules`` — with the teacher's family in
the input instead of a catalog read, and the two decisions (``student.search``, ``student.pareto``)."""
import unittest

from khai.core.errors import KhaiError
from khai.core.validation import validate_json
from khai.op.decisions import DecisionCall
from khai_pytorch.gear.decisions.nas.components import (
    PARETO_INPUT,
    SEARCH_INPUT,
    decide_pareto,
    decide_search,
    pareto_output_schema,
    search_output_schema,
    select_pareto,
)
from khai_pytorch.gear.decisions.nas.pareto import choose, pareto_front
from khai_pytorch.gear.decisions.nas.strategies import propose

KPI = {
    "objectives": [{"task": "t", "metric": "m", "direction": "maximize", "target": 0.5}],
    "guards": [{"task": "system", "metric": "latency_ms", "max": 40}],
}
FAMILY = ["teacher-s", "teacher-m", "other"]   # the teacher's variants, then its family's other model


def student(sid, m, latency):
    return {
        "id": sid,
        "metrics": {"t": {"m": m}},
        "measured": {"latency_ms": latency},
        "checkpoint": {"id": sid},
    }


def search_request(**changes):
    return {"schema_version": 1, "strategy": "rule", "model": "teacher", "space": {"method": "catalog"},
            "candidates": 4, "id_chars": 60, "history": [], **changes}


class SearchTests(unittest.TestCase):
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

    def test_catalog_defaults_to_the_teachers_family_the_request_carries(self):
        proposed = propose(search_request(family=FAMILY), [])
        self.assertEqual([s["spec"]["variant"] for s in proposed], FAMILY)
        named = search_request(family=FAMILY, space={"method": "catalog", "candidates": ["a"]})
        self.assertEqual([s["spec"]["variant"] for s in propose(named, [])], ["a"])   # the space wins
        for no_family in (search_request(model="unknown"), search_request(model="unknown", family=[])):
            with self.subTest(no_family=sorted(no_family)), self.assertRaises(KhaiError) as caught:
                propose(no_family, [])
            self.assertEqual(caught.exception.code, "invalid_space")
            self.assertIn("unknown", str(caught.exception))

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


class SearchDecisionTests(unittest.TestCase):
    """``student.search``: the proposal, skipping the students earlier rounds scored."""

    def test_the_decision_proposes_untried_students_and_never_asks(self):
        request = search_request(family=FAMILY, candidates=2, base={"id": "teacher"})
        validate_json(request, SEARCH_INPUT)
        for ask in (True, False):
            result = decide_search(DecisionCall(request, None, ask))
            self.assertEqual(result["reason"], "2 untried candidates by the rule strategy")
            self.assertEqual(result["decision"], {"schema_version": 1, "students": [
                {"id": "s_variant-teacher-s", "spec": {"variant": "teacher-s"}},
                {"id": "s_variant-teacher-m", "spec": {"variant": "teacher-m"}}]})
            validate_json(result["decision"], search_output_schema())
        scored = [[{"id": "s_variant-teacher-s"}, {"id": "s_variant-teacher-m"}]]
        later = decide_search(DecisionCall({**request, "history": scored}, None, ask=False))
        self.assertEqual([s["spec"]["variant"] for s in later["decision"]["students"]], ["other"])

    def test_the_input_schema_names_the_family_and_refuses_unknown_fields(self):
        for wrong in (search_request(family="teacher-s"), search_request(catalog={}),
                      {key: value for key, value in search_request().items() if key != "id_chars"}):
            with self.subTest(wrong=sorted(wrong)), self.assertRaises(ValueError):
                validate_json(wrong, SEARCH_INPUT)

    def test_an_unknown_strategy_is_the_rules_typed_error(self):
        request = search_request(strategy="other", family=FAMILY)
        validate_json(request, SEARCH_INPUT)
        with self.assertRaises(KhaiError) as caught:
            decide_search(DecisionCall(request, None, ask=False))
        self.assertEqual(caught.exception.code, "unknown_strategy")


class ParetoDecisionTests(unittest.TestCase):
    """``student.pareto``: the pick with its reason, inside the output schema in every case."""

    def decide(self, scores, history=()):
        request = {"schema_version": 1, "scores": scores, "history": list(history), "kpi": KPI, "patience": 1}
        validate_json(request, PARETO_INPUT)
        result = decide_pareto(DecisionCall(request, None, ask=True))    # it never asks
        validate_json(result["decision"], pareto_output_schema())
        return result

    def test_the_best_student_that_holds_the_guards_is_kept(self):
        result = self.decide([student("fast", 0.60, 20), student("good", 0.70, 35)])
        self.assertEqual((result["decision"]["chosen"], result["decision"]["student"]), ("good", {"id": "good"}))
        self.assertEqual(result["reason"], "good is the best student that holds every guard")

    def test_when_nothing_fits_the_fastest_is_kept_with_the_coded_shortfall(self):
        result = self.decide([student("slow", 0.9, 90), student("slower", 0.95, 120)])
        self.assertEqual(result["decision"]["chosen"], "slow")
        self.assertEqual(result["decision"]["shortfall"]["action"], "stop_with_best")
        self.assertEqual(result["reason"], "no student holds every guard: slow is the fastest")

    def test_no_student_or_no_checkpoint_gives_nulls_inside_the_output_schema(self):
        """tao-khai's ``ParetoChoice`` contract types ``chosen`` and ``student`` as non-null; the
        rule returns null for them here, so this decision's output schema says so."""
        empty = self.decide([])
        self.assertEqual((empty["decision"]["chosen"], empty["decision"]["student"]), (None, None))
        self.assertEqual(empty["reason"], "no student was scored")
        bare = student("good", 0.70, 35)
        del bare["checkpoint"]
        self.assertIsNone(self.decide([bare])["decision"]["student"])


if __name__ == "__main__":
    unittest.main()
