# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""siglip2-pas's manifest methods: the model's own ``methods`` bind it to the deterministic_v2 pair
(the dv2 gap report is the input of dv2 mining), ranking above ``astra_attribute``'s
``default_for`` claim on its ``attribute_prompts`` trait and the data gear's ``methods`` — while a
site's ``methods.<module>.default`` still wins."""

from khai.core.cv.defaults import load as load_defaults
from khai.core.cv.resolved import (
    bound_levels,
    default_method,
    method_choice,
    method_levels,
)
from khai.op.registry import contracts

# The data gear's ``gear.yaml`` methods — the ``gear`` level ``method_levels`` fills where its
# declarations are installed; the suites have no describe documents, so the level is named here.
GEAR_METHODS = {"gap_analysis": "task_metrics", "mining": "knn_embedding"}


def _resolve(manifest, module, levels=None):
    """``(name, source)`` of ``module`` for ``manifest`` at ``levels`` (default: the gear's)."""
    named = bound_levels(manifest, module, levels or {"gear": GEAR_METHODS[module]})
    return default_method(module, named, contracts())


def test_siglip2_pas_resolves_the_deterministic_v2_pair(catalog_manifests):
    """With no site override both modules resolve to deterministic_v2 at the model level: dv2 mining
    reads the dv2 gap report, so the pair is mandatory; the manifest beats astra_attribute's
    ``default_for`` and the gear's own methods."""
    manifest = catalog_manifests["siglip2_pas"]
    assert manifest["methods"] == {
        "gap_analysis": "deterministic_v2",
        "mining": "deterministic_v2",
    }
    for module in ("gap_analysis", "mining"):
        name, source = _resolve(manifest, module)
        assert (name, source) == ("deterministic_v2", "model")


def test_siglip2_pas_job_values_resolve_the_pair(catalog_manifests):
    """``method_choice`` fills the dv2 params a mine Job carries (``selected`` names none)."""
    defaults = load_defaults()
    manifest = catalog_manifests["siglip2_pas"]
    for module in ("gap_analysis", "mining"):
        choice = method_choice(defaults, module, methods=contracts(), model=manifest)
        assert choice["name"] == "deterministic_v2"
        assert isinstance(choice["params"], dict)


def test_siglip2_is_unchanged(catalog_manifests):
    """Plain siglip2 states no trait and no manifest methods: astra_attribute's claim does not
    match it, so both modules keep the gear's defaults."""
    manifest = catalog_manifests["siglip2"]
    assert "attribute_prompts" not in (manifest.get("traits") or ())
    assert not manifest.get("methods")
    assert _resolve(manifest, "gap_analysis") == ("task_metrics", "default")
    assert _resolve(manifest, "mining") == ("knn_embedding", "default")


def test_a_site_override_still_wins(catalog_manifests):
    """The site level ranks above the manifest's own methods: ``methods.<module>.default`` of the
    CV defaults resolves over deterministic_v2."""
    defaults = load_defaults({"methods": {
        "gap_analysis": {"default": "task_metrics"},
        "mining": {"default": "knn_embedding"},
    }})
    manifest = catalog_manifests["siglip2_pas"]
    for module in ("gap_analysis", "mining"):
        levels = method_levels(defaults).get(module) or {}
        name, source = _resolve(manifest, module, levels)
        assert (name, source) == (GEAR_METHODS[module], "site")


def test_the_request_method_still_wins(catalog_manifests):
    """The request's own ``method`` outranks the manifest pair."""
    defaults = load_defaults()
    manifest = catalog_manifests["siglip2_pas"]
    choice = method_choice(
        defaults, "gap_analysis", {"method": {"name": "task_metrics"}},
        methods=contracts(), model=manifest,
    )
    assert choice["name"] == "task_metrics"
