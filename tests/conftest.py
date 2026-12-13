"""Shared fixtures. DB tests use <db>_test, migrated and truncated once per session."""

from __future__ import annotations

import urllib.request

import pytest

from churnguard.core.config import SettingsError, load_settings
from churnguard.core.paths import REPO_ROOT

RAW_XLSX = REPO_ROOT / "data" / "raw" / "E_Commerce_Dataset.xlsx"
_CACHE: dict[str, object] = {}


def db_settings():
    """Settings when Postgres answers, else None (cached for the session)."""
    if "settings" not in _CACHE:
        from churnguard.core.db import is_reachable

        try:
            s = load_settings()
            _CACHE["settings"] = s if is_reachable(s) else None
        except SettingsError:
            _CACHE["settings"] = None
    return _CACHE["settings"]


def mlflow_up() -> bool:
    if "mlflow" not in _CACHE:
        try:
            urllib.request.urlopen("http://127.0.0.1:5000/health", timeout=2)
            _CACHE["mlflow"] = True
        except OSError:
            _CACHE["mlflow"] = False
    return bool(_CACHE["mlflow"])


def pytest_collection_modifyitems(config, items):
    for item in items:
        if "db" in item.keywords and db_settings() is None:
            item.add_marker(pytest.mark.skip(reason="Postgres not reachable: run `make env` and `make up`"))
        if "data" in item.keywords and not RAW_XLSX.exists():
            item.add_marker(pytest.mark.skip(reason="data/raw/E_Commerce_Dataset.xlsx missing (git-ignored)"))
        if "mlflow" in item.keywords and not mlflow_up():
            item.add_marker(pytest.mark.skip(reason="MLflow not reachable on 127.0.0.1:5000: run `make up`"))


@pytest.fixture(scope="session")
def settings():
    s = db_settings()
    if s is None:
        pytest.skip("Postgres not reachable")
    return s


@pytest.fixture(scope="session")
def test_db(settings):
    from churnguard.core.db import apply_migrations, connect, ensure_database, truncate_all

    ensure_database(settings, settings.test_db)
    apply_migrations(settings, settings.test_db, REPO_ROOT / "db" / "migrations")
    with connect(settings, "admin", settings.test_db, autocommit=True) as conn:
        truncate_all(conn)
    return settings.test_db


@pytest.fixture(scope="session")
def training_run_factory(settings, test_db, tmp_path_factory):
    """Run stages 0..to_stage once per session (cached) against the test database, without MLflow.
    Returns (RunResult, terminal text)."""
    import io

    from churnguard.core.paths import Paths
    from churnguard.core.runner import RunOptions, run_training

    cache: dict[str, tuple] = {}

    def run(to_stage: int, **options):
        key = f"{to_stage}:{sorted(options.items())!r}"
        if key not in cache:
            out = io.StringIO()
            work = tmp_path_factory.mktemp(f"run_to_{to_stage}")
            opts = RunOptions(to_stage=to_stage, database="test", mlflow=False, **options)
            cache[key] = (run_training(opts, settings=settings, paths=Paths(work=work), out=out), out.getvalue())
        return cache[key]

    return run


@pytest.fixture(scope="session")
def promoted_model(training_run_factory, settings, test_db):
    """v2.0.0 trained (stages 0-5, cached) and in production in the test database. The first stage-5 run of a
    session registers v2.0.0 and copies models/registry/v2.0.0/ into its work folder; scoring runs use that
    work folder (work = run_dir.parent.parent)."""
    from types import SimpleNamespace

    from churnguard.core.db import connect
    from churnguard.core.registry import production_row, promote

    result, _ = training_run_factory(5)
    work = result.run_dir.parent.parent
    assert (work / "models" / "registry" / "v2.0.0" / "model.ubj").exists(), (
        "models/registry/v2.0.0 is not in the cached stage-5 work folder; run the session from a fresh test DB"
    )
    with connect(settings, "app", test_db) as conn:
        row = production_row(conn)
        if row is None or row["version"] != "v2.0.0":
            promote(conn, "v2.0.0", "pytest", "promoted_model fixture")
            row = production_row(conn)
    return SimpleNamespace(work=work, version="v2.0.0", model_version_id=row["model_version_id"], training=result)
