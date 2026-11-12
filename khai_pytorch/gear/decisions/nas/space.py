# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""The search space a workflow declares (``khai.core.cv.schema.SearchSpace``: method, candidates,
options, experimental).

Search methods (``vocab.SearchMethod``):

* ``catalog``         pretrained candidates: the space's ``candidates``, by default the smaller members
                      of the teacher's family from the khai model manifests (``variants``, listed
                      smallest first, then the other manifests of its ``family``); ``measure_students``
                      (not built yet) is to drop those that cannot meet the limits
* ``weight_sharing``  pruned / supernet subnets of the teacher (experimental: needs
                      ``experimental: true``)
* ``agentic``         Astra-proposed architecture edits (experimental: needs ``experimental: true``)

``check_method`` refuses an experimental method without the opt-in and a method whose search is not built
yet; the ``search_student`` builder calls it when the workflow is built, the controller again when it
runs.
"""

from collections.abc import Mapping
from typing import Any

from khai.core.cv.vocab import EXPERIMENTAL_SEARCH, ErrorCode, IdPrefix, SearchMethod
from khai.core.errors import CapabilityError

from khai.harness.cv.errors import fail
from khai.harness.cv.registries.packaged import model_manifests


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


def family_members(teacher: str) -> list[str]:
    """The teacher's family from the khai model manifests: its ``variants`` (smallest first),
    then the other manifests of its ``family``. Empty for a model without a built-in manifest.
    """
    manifests = list(model_manifests().values())
    own = next((manifest for manifest in manifests if manifest["id"] == teacher), None)
    if own is None:
        return []
    family = own.get("family")
    others = [
        manifest["id"]
        for manifest in manifests
        if family and manifest.get("family") == family and manifest["id"] != teacher
    ]
    return [*(own.get("variants") or []), *others]


def catalog_candidates(space: Mapping[str, Any], teacher: str) -> list[str]:
    """The catalog candidates, in the order the controller tries them: the space's ``candidates``, else
    the teacher's family (``family_members``); fails ``invalid_space`` when there is none.
    """
    candidates = space.get("candidates") or family_members(teacher)
    if not candidates:
        fail(
            ErrorCode.INVALID_SPACE,
            f"No catalog candidate for {teacher}: its manifest declares no variants or family",
            remediation="Name the candidates in search_space.candidates",
        )
    return list(candidates)


def spec_id(spec, chars):
    """A stable, readable id for a candidate spec (``s_<key>-<value>`` per key, dots as ``p``, cut to
    ``chars`` (``limits.student_id_chars``)).
    """
    readable = "_".join(f"{key}-{spec[key]}" for key in sorted(spec)).replace(".", "p")
    return f"{IdPrefix.STUDENT.value}_{readable}"[:chars]
