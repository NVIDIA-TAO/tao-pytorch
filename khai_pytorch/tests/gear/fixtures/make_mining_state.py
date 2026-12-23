# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Record the run state the mining gear's layouts set, which the ``train`` layout reads:
``mining_state.json``, which ``tests/gear/test_decision_layouts.py`` gives to ``model.train.layout``.

``train`` is part of no gear and imports nothing of the gear that mines; the two meet in the run
state alone. So the state is recorded from that gear's own registered decisions and kept as a
file. It needs the data gear's plug-in installed beside this one (its ``khai.stacks`` entry
point); nothing here imports its package: the decisions are the ones tao-khai's operation runtime
finds (``khai.op.plugins.registries``).

    PYTHONPATH=<tao-khai>:<tao-pytorch>:<tao-data-services> \\
        python tests/gear/fixtures/make_mining_state.py

The file is ``{"recorded_from": {<repository>: <commit>}, "layouts": [{"component", "input",
"state"}]}``: each layout's decide input and the ``state`` of its decision, for round 2 of a
workflow that routes, mines and trains.
"""

import inspect
import json
import subprocess
from pathlib import Path
from typing import Any

from khai.op import plugins
from khai.op.decisions import decide

OUTPUT = Path(__file__).with_name("mining_state.json")
POLICY = {"embedding_space": "space.v1", "top_k": 5, "max_samples": 100, "similarity_threshold": 0.0}
STATE = {
    "binding": {"failure_kinds": ["miss", "false_alarm"], "supports_epochs": True, "config": {}},
    "datasets": {role: {"uri": f"file:///{role}"} for role in ("proxy", "mining_pool", "benchmark")},
    "defaults": {"methods": {"mining": {"default": "knn_embedding"}}},
}
STEPS = (
    ("data.route.layout", "i2_route", {"policy": POLICY, "routed_kinds": None}),
    (
        "data.mine.layout",
        "i2_select",
        {"policy": POLICY, "pool": "mining_pool", "query": "proxy", "heldout": ["benchmark"]},
    ),
)


def _commit(function: Any) -> tuple[str, str]:
    """``(repository, commit)`` of the checkout that holds ``function``."""
    folder = Path(inspect.getsourcefile(function)).parent

    def git(*arguments: str) -> str:
        command = ["git", "-C", str(folder), *arguments]
        return subprocess.run(command, capture_output=True, text=True, check=True).stdout.strip()

    return Path(git("rev-parse", "--show-toplevel")).name, git("rev-parse", "HEAD")


def recorded() -> dict[str, Any]:
    """The file's document: every step's layout input and the state its decision sets, each
    layout reading the state the ones before it set.
    """
    decisions = plugins.registries().decisions
    layouts, state, commits = [], dict(STATE), {}
    for component, step_id, options in STEPS:
        layout_input = {"schema_version": 1, "step_id": step_id, "options": options, "state": dict(state)}
        decision = decide({"component": component, "input": layout_input, "ask": False}, decisions)["decision"]
        layouts.append({"component": component, "input": layout_input, "state": decision["state"]})
        state.update(decision["state"])
        commits.update([_commit(decisions[component].decide)])
    return {"recorded_from": commits, "layouts": layouts}


if __name__ == "__main__":
    OUTPUT.write_text(json.dumps(recorded(), indent=1, sort_keys=True) + "\n")
