from datetime import UTC, datetime, timedelta, timezone

import pytest

from churnguard.core.paths import REPO_ROOT, Paths, make_run_id


def test_repo_root_is_the_project():
    assert (REPO_ROOT / "pyproject.toml").is_file()
    assert (REPO_ROOT / "src" / "churnguard").is_dir()


def test_make_run_id_uses_utc_and_the_first_8_chars():
    when = datetime(2026, 12, 20, 11, 15, 0, tzinfo=timezone(timedelta(hours=1)))
    run_id = make_run_id("training", "3f9a2c1d-5d1b-4f0e-9a43-0c2b8e61d7aa", when)
    assert run_id == "20261220-101500_training_3f9a2c1d"


def test_make_run_id_rejects_naive_time_and_unknown_kind():
    with pytest.raises(ValueError):
        make_run_id("training", "3f9a2c1d-5d1b-4f0e-9a43-0c2b8e61d7aa", datetime(2026, 12, 20))
    with pytest.raises(ValueError):
        make_run_id("nightly", "3f9a2c1d-5d1b-4f0e-9a43-0c2b8e61d7aa", datetime(2026, 12, 20, tzinfo=UTC))


def test_work_folder_moves_only_run_outputs(tmp_path):
    p = Paths(work=tmp_path)
    assert p.runs_dir == tmp_path / "runs"
    assert p.registry_dir == tmp_path / "models" / "registry"
    assert p.mlartifacts_dir == tmp_path / "mlartifacts"
    assert p.model_config == REPO_ROOT / "config" / "model.yaml"
    assert p.golden_dir == REPO_ROOT / "tests" / "golden"
    assert p.migrations_dir == REPO_ROOT / "db" / "migrations"
    assert p.stage_dir("r1", "stage0-ingest") == tmp_path / "runs" / "r1" / "stage0-ingest"


def test_rel_prefers_the_work_base_then_the_repo(tmp_path):
    p = Paths(work=tmp_path)
    assert p.rel(tmp_path / "runs" / "r1") == "runs/r1"
    assert p.rel(REPO_ROOT / "config" / "model.yaml") == "config/model.yaml"
    assert Paths().rel(REPO_ROOT / "models" / "registry" / "v2.0.0") == "models/registry/v2.0.0"
