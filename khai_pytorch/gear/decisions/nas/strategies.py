# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""NAS controller strategies: propose the next students from the space and the scores so far (the coded
default of the decision points ``search_space`` and ``students``).

``rule``            deterministic: untried ``catalog`` candidates in their declared order (the baseline
                    every ablation compares with).
``astra_enhanced``  Astra narrows the space (``search_space``) and the rule searches inside it.
``astra_direct``    Astra proposes the candidates itself (``students``); the runner validates them
                    against the space.

The two Astra strategies answer through the decision-point handoff (the runner's saved decision point →
CV Agent); they are not built yet. By default the policy answers decision points; the CV Agent answers
only with ``answerer: agent`` (given to the runner through ``Runner.answer_decision``).
"""

from khai.core.cv.vocab import ErrorCode, Strategy
from khai.core.errors import CapabilityError

from khai.harness.cv.errors import fail
from khai_pytorch.gear.decisions.nas.space import (
    catalog_candidates,
    check_method,
    spec_id,
)


def _rule(request, tried):
    """The ``rule`` strategy: the first ``candidates`` catalog candidates not yet ``tried``, each
    ``{id, spec: {variant}}``.
    """
    check_method(request["space"])
    specs = [
        {"variant": candidate} for candidate in catalog_candidates(request["space"], request["model"])
    ]
    fresh = [spec for spec in specs if spec_id(spec, request["id_chars"]) not in tried]
    return [
        {"id": spec_id(spec, request["id_chars"]), "spec": spec}
        for spec in fresh[: request["candidates"]]
    ]


def _guided(name):
    """The Astra strategy ``name``, not built yet: proposing with it fails ``not_implemented``."""

    def strategy(request, tried):
        """Fail ``not_implemented``: the strategy answers through the decision-point handoff."""
        fail(
            ErrorCode.NOT_IMPLEMENTED,
            f"Strategy {name} answers through the decision-point handoff, which is not built yet",
            kind=CapabilityError,
            remediation="Use strategy: rule meanwhile",
        )

    return strategy


STRATEGIES = {
    Strategy.RULE: _rule,
    Strategy.ASTRA_ENHANCED: _guided(Strategy.ASTRA_ENHANCED.value),
    Strategy.ASTRA_DIRECT: _guided(Strategy.ASTRA_DIRECT.value),
}


def propose(request, tried):
    """The next ``request["candidates"]`` students for the teacher ``request["model"]`` from
    ``request["space"]`` by ``request["strategy"]``; ``tried`` is the ids already scored. Fails
    ``unknown_strategy`` for a strategy not in ``STRATEGIES``.
    """
    strategy = request["strategy"]
    if strategy not in STRATEGIES:
        fail(ErrorCode.UNKNOWN_STRATEGY, f"Unknown NAS controller strategy: {strategy}")
    return STRATEGIES[strategy](request, set(tried))
