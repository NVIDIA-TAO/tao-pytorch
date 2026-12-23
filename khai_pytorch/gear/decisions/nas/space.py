# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""The search space a workflow declares (``khai.core.cv.schema.SearchSpace``: method, candidates,
options, experimental).

Search methods (``vocab.SearchMethod``):

* ``catalog``         pretrained candidates: the space's ``candidates``, by default the teacher's
                      ``family`` the request carries (the smaller members of its family from the
                      model catalog: its ``variants``, smallest first, then the other models of its
                      ``family``); ``measure_students`` (not built yet) is to drop those that cannot
                      meet the limits
* ``weight_sharing``  pruned / supernet subnets of the teacher (experimental: needs
                      ``experimental: true``)
* ``agentic``         agent-proposed architecture edits (experimental: needs ``experimental: true``)

``check_method`` refuses an experimental method without the opt-in and a method whose search is not
built yet. The rule reads no model catalog: whoever sends the request resolves the teacher's family
and passes it as ``family``.
"""

from collections.abc import Mapping
from typing import Any

from khai.core.cv.api import fail
from khai.core.cv.api import ErrorCode, SearchMethod
from khai.core.cv.api import CapabilityError

from khai_pytorch.gear.names import EXPERIMENTAL_SEARCH, STUDENT_ID_PREFIX


def check_method(space: Mapping[str, Any]) -> SearchMethod:
    """The space's search method, if this controller can search it: fails ``experimental_space`` for an
    experimental method without ``experimental: true``, ``not_implemented`` for any method but
    ``catalog``.
    """
    method = SearchMethod(space["method"])
    if method in EXPERIMENTAL_SEARCH and not space.get("experimental"):
        fail(
            ErrorCode.EXPERIMENTAL_SPACE,
            f"Search method {method.value} is experimental",
            kind=CapabilityError,
            remediation="Set search_space.experimental: true to try it, or use method: catalog",
        )
    if method != SearchMethod.CATALOG:
        fail(
            ErrorCode.NOT_IMPLEMENTED,
            f"Search method {method.value} is designed, not built yet (nas.{method.value})",
            kind=CapabilityError,
            remediation="Use search_space.method: catalog",
        )
    return method


def catalog_candidates(request: Mapping[str, Any]) -> list[str]:
    """The catalog candidates of a search ``request``, in the order the controller tries them: its
    space's ``candidates``, else the teacher's ``family``; fails ``invalid_space`` when there is none.
    """
    candidates = request["space"].get("candidates") or request.get("family")
    if not candidates:
        fail(
            ErrorCode.INVALID_SPACE,
            f"No catalog candidate for {request['model']}: the search space names none and the "
            "request carries no family (its catalog entry declares no variants or family)",
            remediation="Name the candidates in search_space.candidates",
        )
    return list(candidates)


def spec_id(spec: Mapping[str, Any], chars: int) -> str:
    """A stable, readable id for a candidate spec (``s_<key>-<value>`` per key, dots as ``p``, cut to
    ``chars`` (the gear's own ``student_id_chars`` default, ``gear.yaml``)).
    """
    readable = "_".join(f"{key}-{spec[key]}" for key in sorted(spec)).replace(".", "p")
    return f"{STUDENT_ID_PREFIX}_{readable}"[:chars]
