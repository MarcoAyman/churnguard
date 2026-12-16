import json

import pytest

from churnguard.core.config import load_model_config
from churnguard.stages.stage5_evaluation_registry.registry import (
    RegistryError,
    finalize_staging,
    stage_files,
    verify_registered,
)

REGISTRY_FILES = tuple(load_model_config().section("stage5-evaluation_registry")["registry_files"])
PRODUCED_BY = {name: "stage4-training" for name in REGISTRY_FILES[:-1]}


def test_the_registry_file_list_lives_only_in_config():
    import churnguard.stages.stage5_evaluation_registry.registry as registry

    assert not hasattr(registry, "REGISTRY_FILES") and REGISTRY_FILES[-1] == "manifest.json"


def _sources(tmp_path):
    src = {}
    for name in REGISTRY_FILES[:-1]:
        p = tmp_path / "src" / name
        p.parent.mkdir(exist_ok=True)
        p.write_text(name)
        src[name] = p
    return src


def test_stage_files_copies_and_writes_the_registry_manifest(tmp_path):
    staging = stage_files(
        _sources(tmp_path), tmp_path / "registry", "v2.0.0", "abcd1234", {"run_id": "r1"}, produced_by=PRODUCED_BY
    )
    assert sorted(p.name for p in staging.iterdir()) == sorted(REGISTRY_FILES)
    manifest = json.loads((staging / "manifest.json").read_text())
    assert manifest["format"] == "churnguard.registry_manifest/1" and len(manifest["files"]) == 6
    assert manifest["files"]["model.ubj"]["produced_by"] == "stage4-training"
    assert len(manifest["files"]["model.ubj"]["sha256"]) == 64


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


def _registered(tmp_path):
    from churnguard.core.hashing import sha256_file

    reg = tmp_path / "registry"
    final = finalize_staging(stage_files(_sources(tmp_path), reg, "v2.0.0", "abcd1234", {}), reg, "v2.0.0")
    files = json.loads((final / "manifest.json").read_text())["files"]
    sha = {name: (v["sha256"] if isinstance(v, dict) else v) for name, v in files.items()}
    row = {
        "model_sha256": sha["model.ubj"],
        "bundle_sha256": sha["feature_bundle.json"],
        "reference_profile_sha256": sha["reference_profile.json"],
        "decision_threshold": 0.38017091155052185,
        "medium_floor": 0.23017091155052186,
        "manifest_sha256": sha256_file(final / "manifest.json"),
        "artifact_dir": "models/registry/v2.0.0/",
    }
    current = {k: row[k] for k in ("model_sha256", "bundle_sha256", "reference_profile_sha256")}
    current.update(decision_threshold=row["decision_threshold"], medium_floor=row["medium_floor"])
    return final, row, current


def test_verify_registered_accepts_an_identical_rerun(tmp_path):
    final, row, current = _registered(tmp_path)
    assert verify_registered(row, current, final, REGISTRY_FILES) == []


def test_verify_registered_names_every_difference(tmp_path):
    final, row, current = _registered(tmp_path)
    changed = {**current, "reference_profile_sha256": "f" * 64, "medium_floor": 0.11}
    (final / "thresholds.json").write_text("tampered")
    (final / "extra.txt").write_text("x")
    diffs = verify_registered(row, changed, final, REGISTRY_FILES)
    text = " | ".join(diffs)
    assert len(diffs) == 4, diffs
    assert "reference_profile_sha256" in text and "medium_floor" in text
    assert "thresholds.json" in text and "extra.txt" in text
