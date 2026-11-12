# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""The SearchReport (``search-report.v1``): every student tried, its scores and measurements, the Pareto
front and the chosen one; its place is ``runs/<id>/reports/search.json`` (``khai.core.cv.runs.REPORTS``).

``search_report`` builds and validates the document from plain data; collecting that data from a finished
run (each round's ``student_eval`` scores and the last ``keep_pareto`` result) is not built yet.
"""

from dataclasses import dataclass
from typing import Any

from khai.core.cv.schema import SearchReport

from khai.harness.cv.documents import SCHEMA_VERSION
from khai_pytorch.gear.decisions.nas.pareto import pareto_front, scored


@dataclass(frozen=True)
class Search:
    """One model-gear search: its run, the teacher, the deployment target, the strategy and space, the
    KPI, and the stop reason and data blend the report records.
    """

    run_id: str
    teacher: Any
    deployment: Any
    strategy: str
    space: Any
    kpi: Any
    stop_reason: str = ""
    data_blend: Any = None


def search_report(search, rounds, chosen=None):
    """The validated SearchReport of ``search``: every student of ``rounds`` scored (``guards_hold``)
    and numbered by round, the Pareto front over all of them and ``chosen`` (a student id). ``rounds``:
    one list of students per search round, each ``{id, spec, metrics, measured, checkpoint?}``.
    """
    kpi = search.kpi
    students = [
        {**scored(student, kpi), "round": number}
        for number, round_students in enumerate(rounds, 1)
        for student in round_students
    ]
    document = {
        "schema_version": SCHEMA_VERSION,
        "run_id": search.run_id,
        "teacher": search.teacher,
        "deployment": search.deployment,
        "strategy": search.strategy,
        "space": search.space,
        "students": students,
        "front": pareto_front(students, kpi),
        "chosen": chosen,
        "stop_reason": search.stop_reason,
        **({"data_blend": search.data_blend} if search.data_blend else {}),
    }
    SearchReport.check(document, "search report")
    return document
