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
    # project_runs scores a simulated month into the shared test DB (customers, predictions referencing v3.0.1);
    # tests that use it run last, so the tests that expect an empty operations schema still find it empty.
    items.sort(key=lambda item: "project_runs" in getattr(item, "fixturenames", ()))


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
    Returns (RunResult, terminal text).

    A run that registers a model also snapshots, right after the run, its model_versions row and the registry
    event count into run.registrations[model_version_id]. The test DB is shared by the session and
    promoted_model later promotes that same v3.0.1, so a test of what stage 5 registered must read the
    snapshot, not the live row (which depends on test order)."""
    import io

    from churnguard.core.db import connect
    from churnguard.core.paths import Paths
    from churnguard.core.runner import RunOptions, run_training

    cache: dict[str, tuple] = {}
    registrations: dict[int, dict] = {}

    def run(to_stage: int, **options):
        key = f"{to_stage}:{sorted(options.items())!r}"
        if key not in cache:
            out = io.StringIO()
            work = tmp_path_factory.mktemp(f"run_to_{to_stage}")
            opts = RunOptions(to_stage=to_stage, database="test", mlflow=False, **options)
            result = run_training(opts, settings=settings, paths=Paths(work=work), out=out)
            cache[key] = (result, out.getvalue())
            if result.model_version_id is not None:
                with connect(settings, "app", test_db) as conn:
                    row = conn.execute(
                        "SELECT stage::text, gates_passed, artifact_dir, trained_by_run_id::text, "
                        "decision_threshold FROM model_versions WHERE model_version_id = %s",
                        (result.model_version_id,),
                    ).fetchone()
                    events = conn.execute("SELECT count(*) FROM pipeline_events WHERE step = 'registry'").fetchone()[0]
                registrations[result.model_version_id] = {"row": row, "registry_events": events}
        return cache[key]

    run.registrations = registrations
    return run


@pytest.fixture(scope="session")
def promoted_model(training_run_factory, settings, test_db):
    """v3.0.1 trained (stages 0-5, cached) and in production in the test database. The first stage-5 run of a
    session registers v3.0.1 and copies models/registry/v3.0.1/ into its work folder; scoring runs use that
    work folder (work = run_dir.parent.parent)."""
    from types import SimpleNamespace

    from churnguard.core.db import connect
    from churnguard.core.registry import production_row, promote

    result, _ = training_run_factory(5)
    work = result.run_dir.parent.parent
    assert (work / "models" / "registry" / "v3.0.1" / "model.ubj").exists(), (
        "models/registry/v3.0.1 is not in the cached stage-5 work folder; run the session from a fresh test DB"
    )
    with connect(settings, "app", test_db) as conn:
        row = production_row(conn)
        if row is None or row["version"] != "v3.0.1":
            promote(conn, "v3.0.1", "pytest", "promoted_model fixture")
            row = production_row(conn)
    return SimpleNamespace(work=work, version="v3.0.1", model_version_id=row["model_version_id"], training=result)


@pytest.fixture(scope="session")
def project_runs(promoted_model, settings):
    """Real runs in the test DB: one completed Run project (training + simulated month scored) and one Run project
    whose training fails at the stage 5 golden check (tolerance -1 always fails). Nothing is invented."""
    import io
    from types import SimpleNamespace

    from churnguard.core.paths import Paths
    from churnguard.core.runner import RunOptions, run_project
    from churnguard.simulator.drops import reset

    paths = Paths(work=promoted_model.work)
    reset(paths)
    done = run_project(
        RunOptions(database="test", mlflow=False, scenario="steady"), settings=settings, paths=paths, out=io.StringIO()
    )
    failed = run_project(
        RunOptions(
            database="test", mlflow=False, config_overrides={"stage5-evaluation_registry": {"golden_abs_tol": -1.0}}
        ),
        settings=settings,
        paths=paths,
        out=io.StringIO(),
    )
    assert done.training.status == "completed" and done.scoring is not None
    assert failed.training.failed_stage == "stage5-evaluation_registry"
    return SimpleNamespace(paths=paths, done=done, failed=failed)


@pytest.fixture
def page_env(project_runs, monkeypatch):
    """The dashboard reads the test DB and the project runs' work folder; a request left by a test is removed."""
    monkeypatch.setenv("CHURNGUARD_DATABASE", "test")
    monkeypatch.setenv("CHURNGUARD_WORK_DIR", str(project_runs.paths.base))
    from dashboard import queries

    queries.get_db.cache_clear()
    yield project_runs
    pending = project_runs.paths.requests_dir / "pending.json"
    pending.unlink(missing_ok=True)
