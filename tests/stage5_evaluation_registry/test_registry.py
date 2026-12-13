import json

import pytest

from churnguard.stages.stage5_evaluation_registry.registry import (
    REGISTRY_FILES,
    RegistryError,
    finalize_staging,
    stage_files,
)


def _sources(tmp_path):
    src = {}
    for name in REGISTRY_FILES[:-1]:
        p = tmp_path / "src" / name
        p.parent.mkdir(exist_ok=True)
        p.write_text(name)
        src[name] = p
    return src


def test_stage_files_copies_and_writes_the_registry_manifest(tmp_path):
    staging = stage_files(_sources(tmp_path), tmp_path / "registry", "v2.0.0", "abcd1234", {"run_id": "r1"})
    assert sorted(p.name for p in staging.iterdir()) == sorted(REGISTRY_FILES)
    manifest = json.loads((staging / "manifest.json").read_text())
    assert manifest["format"] == "churnguard.registry_manifest/1" and len(manifest["files"]) == 6


def test_finalize_renames_and_refuses_an_existing_folder(tmp_path):
    reg = tmp_path / "registry"
    staging = stage_files(_sources(tmp_path), reg, "v2.0.0", "abcd1234", {})
    final = finalize_staging(staging, reg, "v2.0.0")
    assert final == reg / "v2.0.0" and final.is_dir() and not staging.exists()
    staging2 = stage_files(_sources(tmp_path), reg, "v2.0.0", "ef567890", {})
    with pytest.raises(RegistryError, match="already exists"):
        finalize_staging(staging2, reg, "v2.0.0")


def test_a_tampered_source_is_refused(tmp_path):
    src = _sources(tmp_path)
    expected = {name: "0" * 64 for name in src}
    with pytest.raises(RegistryError, match="sha256"):
        stage_files(src, tmp_path / "registry", "v2.0.0", "abcd1234", {}, expected_sha256=expected)
