# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Worker metadata readers validate shared YAML and return independent values."""

import importlib
import shutil
import subprocess
import sys
from types import SimpleNamespace

import pytest
import yaml
from khai.core.cv.catalog import reader as catalog_reader
from khai.core.cv.config import model_recipe, spec
from khai.core.cv.config.spec import ConfigSpec
from khai.op import loader, plugins
from khai.op.plugins import StackPlugin
from khai_pytorch.ops.plugin import PLUGIN as MODEL_PLUGIN


@pytest.fixture
def declared_models(tmp_path, monkeypatch):
    """Isolate the declarations: only the fixture's ``contract_models`` package is declared (the
    session's pytorch declaration and any plug-in-pushed ones are set aside for the test).

    Yields the package folder plus siglip2's real catalog entry, captured before isolation.
    """
    metadata = catalog_reader.model_metadata()["siglip2"]
    package = tmp_path / "contract_models"
    package.mkdir()
    (package / "__init__.py").write_text("")
    monkeypatch.setattr(spec, "_PLUGINS", ())
    monkeypatch.setattr(spec, "_EXTRA", ())
    monkeypatch.syspath_prepend(str(tmp_path))
    importlib.invalidate_caches()
    with spec.installed(ConfigSpec(name="contract", models="contract_models")):
        yield SimpleNamespace(package=package, siglip2=metadata)
    for name in [m for m in sys.modules if m == "contract_models" or m.startswith("contract_models.")]:
        sys.modules.pop(name, None)


@pytest.fixture
def model_file(declared_models):
    """Provide one registered model in the isolated declaration."""
    folder = declared_models.package / "siglip2"
    folder.mkdir()
    path = folder / "catalog.yaml"
    path.write_text(yaml.safe_dump(declared_models.siglip2))
    return path


@pytest.fixture
def task_file(tmp_path, monkeypatch):
    """Provide one declared task in its category folder: an isolated ``contract_tasks`` package
    (the plug-in-pushed and test declarations are set aside for the test).
    """
    profile = loader.task_profile("embedding", "retrieval")
    package = tmp_path / "contract_tasks"
    folder = package / "embedding"
    folder.mkdir(parents=True)
    (package / "__init__.py").write_text("")
    path = folder / "retrieval.yaml"
    path.write_text(yaml.safe_dump(profile.to_json()))
    monkeypatch.setattr(spec, "_PLUGINS", ())
    monkeypatch.setattr(spec, "_EXTRA", ())
    monkeypatch.syspath_prepend(str(tmp_path))
    importlib.invalidate_caches()
    with spec.installed(ConfigSpec(name="contract", tasks="contract_tasks")):
        yield path
    for name in [m for m in sys.modules if m == "contract_tasks" or m.startswith("contract_tasks.")]:
        sys.modules.pop(name, None)


def test_model_catalog_returns_fresh_data_and_observes_file_changes(model_file):
    """Neither caller mutations nor a previous read override current catalog metadata."""
    metadata = loader.model_metadata()
    metadata["siglip2"]["variants"].clear()
    assert loader.model_metadata()["siglip2"]["variants"]
    changed = yaml.safe_load(model_file.read_text())
    changed["description"] = "Updated model description"
    model_file.write_text(yaml.safe_dump(changed))
    catalog_reader._reset_caches()
    assert loader.model_metadata()["siglip2"] == changed


def test_model_catalog_rejects_misplaced_entry(model_file):
    """The model ID determines its registered folder name."""
    model_file.parent.rename(model_file.parent.with_name("wrong"))
    with pytest.raises(ValueError, match="must be filed as siglip2/catalog.yaml"):
        loader.model_metadata()


def test_model_catalog_rejects_duplicate_id(model_file):
    """Duplicate identities cannot silently replace a registered model."""
    duplicate = model_file.parent.with_name("zz_duplicate")
    duplicate.mkdir()
    (duplicate / "catalog.yaml").write_text(model_file.read_text())
    with pytest.raises(ValueError, match="Duplicate model id"):
        loader.model_metadata()


@pytest.mark.parametrize("value", [None, [], {"id": "siglip2"}])
def test_model_catalog_rejects_invalid_metadata(model_file, value):
    """Empty, incorrectly shaped and incomplete documents fail before selection."""
    model_file.write_text(yaml.safe_dump(value))
    with pytest.raises(ValueError, match="contract_models/siglip2/catalog.yaml"):
        loader.model_metadata()


def test_task_catalog_returns_fresh_data_and_observes_file_changes(task_file):
    """Task profiles cannot be corrupted by a caller mutating their nested values."""
    profile = loader.task_profile("embedding", "retrieval")
    profile.metrics.clear()
    assert loader.task_profiles()[profile.id].metrics
    changed = yaml.safe_load(task_file.read_text())
    changed["description"] = "Updated task description"
    task_file.write_text(yaml.safe_dump(changed))
    catalog_reader._task_index.cache_clear()
    assert loader.task_profile("embedding", "retrieval").description == changed["description"]


def test_task_catalog_rejects_misplaced_entry(task_file):
    """Single-profile lookup and listing both validate category placement."""
    folder = task_file.parent.with_name("detection")
    folder.mkdir()
    task_file.rename(folder / task_file.name)
    catalog_reader._task_index.cache_clear()
    with pytest.raises(ValueError, match="filed under detection"):
        loader.task_profiles()
    with pytest.raises(ValueError, match="filed under detection"):
        loader.task_profile("detection", "retrieval")


def test_task_catalog_rejects_duplicate_id(task_file):
    """Two task files may not claim the same public identity."""
    task_file.with_name("duplicate.yaml").write_text(task_file.read_text())
    catalog_reader._task_index.cache_clear()
    with pytest.raises(ValueError, match="Duplicate task profile id"):
        loader.task_profiles()


@pytest.mark.parametrize("value", [None, [], {"id": "embedding.retrieval.v1"}])
def test_task_catalog_rejects_invalid_profile(task_file, value):
    """Invalid profiles produce an error naming the source document."""
    task_file.write_text(yaml.safe_dump(value))
    catalog_reader._task_index.cache_clear()
    with pytest.raises(ValueError, match="task profile contract_tasks/embedding/retrieval.yaml"):
        loader.task_profiles()


@pytest.mark.parametrize("name", ["missing", "../embedding/retrieval", "/embedding/retrieval"])
def test_task_lookup_accepts_only_registered_names(task_file, name):
    """Caller-provided paths cannot access files outside registered catalog entries."""
    assert task_file.exists()
    with pytest.raises(ValueError, match="No task profile"):
        loader.task_profile("embedding", name)



@pytest.mark.parametrize("model_id", ["dinov3", "mask-grounding-dino", "oneformer", "segformer", "siglip2", "siglip2-pas"])
def test_worker_manifest_combines_metadata_and_configuration(model_id):
    """Worker discovery preserves the shared manifest contract and independent results."""
    key = model_id.replace("-", "_")
    manifest = loader.model_manifests()[key]
    assert manifest == {**loader.model_metadata()[model_id], **model_recipe(model_id)}
    manifest["defaults"].clear()
    assert loader.model_manifests()[key]["defaults"]


def test_worker_metadata_loading_needs_no_harness_or_model_frameworks():
    """Standalone workers read shared metadata without any host registry dependency."""
    script = """
import importlib.abc
import sys
class RejectRuntimeImports(importlib.abc.MetaPathFinder):
    def find_spec(self, fullname, path=None, target=None):
        forbidden = {'torch', 'torchvision', 'transformers', 'PIL'}
        if fullname.split('.')[0] in forbidden or fullname == 'khai.harness' \
                or fullname.startswith('khai.harness.'):
            raise AssertionError(fullname)
sys.meta_path.insert(0, RejectRuntimeImports())
from khai.op import plugins
plugins.reset()
plugins.active()
from khai_pytorch.ops.plugin import PLUGIN as MODEL_PLUGIN
from khai.op.loader import layout_issues, model_metadata, model_manifests, task_profiles, task_profile
assert 'siglip2-pas' in model_metadata()
assert model_manifests()['siglip2_pas']['id'] == 'siglip2-pas'
assert layout_issues(MODEL_PLUGIN.packs_root / 'siglip2_pas') == []
assert task_profiles()
assert task_profile('embedding', 'retrieval').id == 'embedding.retrieval.v1'
"""
    subprocess.run([sys.executable, "-c", script], check=True)


@pytest.fixture
def shared_pack_layout(tmp_path):
    """A complete family implementation and a configuration-only catalog variant."""
    models = tmp_path / "models"
    base = models / "siglip2"
    shutil.copytree(MODEL_PLUGIN.packs_root / "_template", base)
    variant = models / "siglip2_pas"
    variant.mkdir()
    for name in ("pack.py", "README.md", "__init__.py"):
        (variant / name).touch()
    # the temporary models folder is a packs root by a fake plug-in installed for the fixture
    fake = StackPlugin(name="fake", operations=frozenset(), packs_root=models,
                       register=lambda tables: None, khai_api={"op": 1, "core": 1})
    with plugins.installed(fake):
        yield base, variant


def test_family_layout_requires_shared_components_or_local_overrides(shared_pack_layout):
    """Shared components satisfy the layout, but missing implementations are still reported."""
    base, variant = shared_pack_layout
    assert loader.layout_issues(variant) == []
    (base / "scripts/train.py").unlink()
    assert loader.layout_issues(variant) == [f"scripts/train.py ({loader.LAYOUT['scripts/train.py']})"]
    (variant / "scripts").mkdir()
    (variant / "scripts/train.py").touch()
    assert loader.layout_issues(variant) == []


@pytest.mark.parametrize("name", ["README.md", "pack.py"])
def test_family_layout_keeps_documentation_and_entry_local(shared_pack_layout, name):
    """A family's files cannot conceal a missing variant entry or documentation."""
    _, variant = shared_pack_layout
    (variant / name).unlink()
    assert loader.layout_issues(variant) == [f"{name} ({loader.LAYOUT[name]})"]


def test_external_packs_cannot_borrow_builtin_layout(shared_pack_layout, tmp_path):
    """An unrelated folder with the same name still needs its own implementation and manifest."""
    _, variant = shared_pack_layout
    external = tmp_path / "external" / variant.name
    shutil.copytree(variant, external)
    issues = loader.layout_issues(external)
    assert any(issue.startswith("manifest.json ") for issue in issues)
    assert any(issue.startswith("model/ ") for issue in issues)


def test_family_layout_only_uses_registered_family_names(shared_pack_layout, monkeypatch):
    """Arbitrary family metadata cannot point layout checks outside registered model folders."""
    _, variant = shared_pack_layout
    manifests = loader.model_manifests()
    manifests[variant.name]["family"] = "../siglip2"
    monkeypatch.setattr(loader, "model_manifests", lambda: manifests)
    assert any(issue.startswith("model/ ") for issue in loader.layout_issues(variant))
