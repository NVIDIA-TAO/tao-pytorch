# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""The model gear's decisions as the plug-in registers them: valid JSON Schemas, exactly the points
``gear/gear.yaml`` names and the layouts ``steps.yaml`` names, served by ``decide`` Jobs, and rules
that import the standard library, ``khai.core`` and their own package only."""

import ast
import sys
import unittest
from pathlib import Path

import yaml
from jsonschema import Draft202012Validator
from khai.core.cv.vocab import Operation
from khai.op.api import register_gear_decisions
from khai.op.decisions import decide
from khai.op.plugins import Registries
from khai_pytorch.gear.decisions import DECISIONS
from khai_pytorch.ops.plugin import PLUGIN

PACKAGE = Path(__file__).resolve().parents[2]
OWN = "khai_pytorch"
GEAR = yaml.safe_load((PACKAGE / "gear" / "gear.yaml").read_text())
POINTS = {"next_fit_action": "decide.fit.next-action", "student_precision": "decide.fit.student-precision",
          "search_space": "student.search", "students": "student.search",
          "pareto_pick": "student.pareto", "student_shortfall": "student.pareto"}
# The layout decisions: registered with no decision point, named by a step type's ``layout``
# (``student_eval``'s step type is declared by the gear's deploy image).
LAYOUTS = {"model.train.layout", "model.search_student.layout", "model.keep_pareto.layout",
           "model.student_eval.layout", "model.quantize.layout"}
# The stage-result decisions: registered with no decision point, named by a workflow's ``result``.
RESULTS = {"model.result"}


def registered():
    """The decisions the plug-in registers, by component."""
    tables = Registries()
    register_gear_decisions(tables, DECISIONS)
    return tables.decisions


def _imports(source):
    for node in ast.walk(ast.parse(source.read_text())):
        if isinstance(node, ast.Import):
            yield from (alias.name for alias in node.names)
        elif isinstance(node, ast.ImportFrom):
            yield "." * node.level + (node.module or "")


class RegisteredDecisionsTests(unittest.TestCase):
    def test_every_registered_decision_has_valid_json_schemas(self):
        for component, decision in registered().items():
            with self.subTest(component=component):
                Draft202012Validator.check_schema(decision.input_schema)
                Draft202012Validator.check_schema(decision.output_schema)
                self.assertEqual(decision.component, component)

    def test_the_plug_in_registers_exactly_the_points_gear_yaml_names(self):
        named = {point: declared["component"] for point, declared in GEAR["decisions"].items()}
        self.assertEqual(named, POINTS)
        self.assertEqual(set(registered()), set(named.values()) | LAYOUTS | RESULTS)
        asking = {decision.point: component for component, decision in registered().items() if decision.point}
        self.assertEqual(asking, {point: named[point] for point in ("next_fit_action", "student_precision")})
        # the search and the pick never ask: each answers two points by rule
        self.assertIsNone(registered()["student.search"].point)
        self.assertIsNone(registered()["student.pareto"].point)
        self.assertTrue(all(declared["summary"] for declared in GEAR["decisions"].values()))

    def test_the_layouts_answer_no_decision_point_and_are_what_steps_yaml_names(self):
        steps = yaml.safe_load((PACKAGE / "gear" / "steps.yaml").read_text())
        named = {step["layout"] for step in steps.values() if "layout" in step}
        self.assertEqual(named | {"model.student_eval.layout"}, LAYOUTS)
        for component in LAYOUTS:
            with self.subTest(component=component):
                self.assertIsNone(registered()[component].point)
                self.assertNotIn(component, [declared["component"] for declared in GEAR["decisions"].values()])

    def test_the_stage_results_answer_no_decision_point_and_are_what_the_workflows_name(self):
        files = sorted((PACKAGE / "gear" / "workflows").glob("*.yaml"))
        workflows = [yaml.safe_load(path.read_text()) for path in files]
        self.assertEqual({workflow["result"] for workflow in workflows if "result" in workflow}, RESULTS)
        for component in RESULTS:
            self.assertIsNone(registered()[component].point)
            self.assertNotIn(component, [declared["component"] for declared in GEAR["decisions"].values()])

    def test_the_plug_in_offers_decide_and_registers_what_describe_looks_up(self):
        """``describe()`` lists each ``gear.yaml`` point from ``Registries.decisions``; the whole
        document is checked in the ops environment (here it clashes with the session's
        configuration declaration, as in ``test_ops_yaml``)."""
        self.assertIn(Operation.DECIDE, PLUGIN.operations)
        self.assertEqual(PLUGIN.gear_root, PACKAGE / "gear")
        for point, declared in GEAR["decisions"].items():
            with self.subTest(point=point):
                self.assertIn(declared["component"], registered())

    def test_a_decide_request_runs_the_registered_rule(self):
        kpi = {"objectives": [{"task": "t", "metric": "m", "direction": "maximize", "target": 0.5}]}
        request = {"point": "next_fit_action", "component": "decide.fit.next-action", "ask": False,
                   "answer": None, "input": {"history": [], "kpi": kpi}}
        result = decide(request, registered())
        self.assertEqual(result["decision"], {"schema_version": 1, "action": "fp16"})
        self.assertEqual(set(decide({**request, "ask": True}, registered())), {"pending"})
        search = {"point": "students", "component": "student.search", "ask": True, "answer": None,
                  "input": {"strategy": "rule", "model": "teacher", "space": {"method": "catalog"},
                            "candidates": 1, "id_chars": 60, "family": ["teacher-s"]}}
        self.assertEqual(decide(search, registered())["decision"]["students"][0]["spec"], {"variant": "teacher-s"})


class DecisionImportRuleTests(unittest.TestCase):
    def test_the_rules_import_the_standard_library_khai_core_and_their_own_package_only(self):
        allowed = ("khai.core", f"{OWN}.gear", f"{OWN}.contracts")
        offenders, sources = [], sorted((PACKAGE / "gear").rglob("*.py"))
        for source in sources:
            for name in _imports(source):
                root = name.split(".")[0]
                inside = any(name == prefix or name.startswith(prefix + ".") for prefix in allowed)
                if not inside and root not in sys.stdlib_module_names:
                    offenders.append(f"{source.relative_to(PACKAGE)}: {name}")
        self.assertEqual(offenders, [])
        self.assertTrue(any("layout" in source.parts for source in sources))


if __name__ == "__main__":
    unittest.main()
