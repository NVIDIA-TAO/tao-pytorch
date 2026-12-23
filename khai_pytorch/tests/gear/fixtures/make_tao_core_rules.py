# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Record what tao-khai's own model-gear rules gave before they left tao-khai:
``tao_core_rules.json``, which the gear's suites compare this repository's declarations and
decisions with now that tao-khai carries no rule of a gear.

Recorded once, from tao-khai commit ``COMMIT`` — the last that carries the rules
(``khai/harness/cv/runner/gears/model_gear/``, ``runner/compose.py`` ``JOB_COMPONENTS``). It needs
that tree's ``khai`` importable in place of the present one, this package, and ``tests/gear``
(the cases are the suites' own):

    PYTHONPATH=<tao-khai at COMMIT>:<tao-pytorch>:tests/gear \\
        python tests/gear/fixtures/make_tao_core_rules.py

The file holds ``recorded_from`` (the commit) and one member per rule:

* ``compress_result``: for each case of ``test_decision_result.CASES``, what tao-khai's
  ``compress_result`` returned for the ended run — ``{"result": <the result parts>}`` — or the
  reason it gave none, ``{"no_result": <reason>}``;
* ``job_components``: for each Job component ``gear/components.yaml`` declares, the operation
  and the ``uses`` (``methods``: the gear modules, ``values``: the decision value groups)
  tao-khai's ``JOB_COMPONENTS`` held for it.
"""

import json
from pathlib import Path
from types import SimpleNamespace
from typing import Any
from urllib.parse import unquote, urlparse

from khai.core.cv.workflows.declarations import load_components
from khai.harness.cv.runner.compose import JOB_COMPONENTS
from khai.harness.cv.runner.gears.common.base import NoResult
from khai.harness.cv.runner.gears.model_gear.result import compress_result
from test_decision_result import CASES, Case

COMMIT = "629fc44426fd93564b275dea576bf828d6fb3a0f"
OUTPUT = Path(__file__).with_name("tao_core_rules.json")
COMPONENTS = Path(__file__).resolve().parents[3] / "gear" / "components.yaml"


class _Store:
    """An artifact store that holds each reference's file where its URI says."""

    def path(self, reference: dict[str, str]) -> Path:
        """The file of ``reference``."""
        return Path(unquote(urlparse(reference["uri"]).path))


def _ended(case: Case) -> SimpleNamespace:
    """``case`` as tao-khai's function reads it: the engine's run record, the step results and
    the artifact store."""
    runner = SimpleNamespace(artifacts=_Store())
    return SimpleNamespace(run=case.engine_run(), results=case.results, runner=runner)


def _compress_result(case: Case) -> dict[str, Any]:
    """What ``compress_result`` gave for ``case``: its result parts, or its ``NoResult`` reason."""
    try:
        return {"result": compress_result(_ended(case))}
    except NoResult as none:
        return {"no_result": str(none)}


def _job_components() -> dict[str, Any]:
    """The operation and ``uses`` of each declared Job component, from ``JOB_COMPONENTS``."""
    declared = load_components(COMPONENTS.parent)
    held = {str(getattr(component, "value", component)): entry for component, entry in JOB_COMPONENTS.items()}
    recorded = {}
    for component in sorted(name for name, entry in declared.items() if entry["operation"]):
        _, operation, _, uses = held[component]
        carried = {"methods": [module.value for module in uses.modules], "values": list(uses.values)}
        recorded[component] = {"operation": operation.value, "uses": carried}
    return recorded


def recorded() -> dict[str, Any]:
    """The file's document."""
    return {
        "recorded_from": {"tao-khai": COMMIT},
        "compress_result": {name: _compress_result(case) for name, case in CASES.items()},
        "job_components": _job_components(),
    }


if __name__ == "__main__":
    OUTPUT.write_text(json.dumps(recorded(), indent=1, sort_keys=True) + "\n")
