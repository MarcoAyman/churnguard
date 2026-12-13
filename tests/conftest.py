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
