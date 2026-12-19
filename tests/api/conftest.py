"""Console API fixtures. Database fixtures reuse project_runs (tests/conftest.py): one completed Run project and one
Run project that failed at the stage 5 golden check, in the test database and a temporary work folder."""

from __future__ import annotations

from types import SimpleNamespace

import pytest
from fastapi.testclient import TestClient

from churnguard.api.main import create_app
from churnguard.api.reader import Reader
from churnguard.core.config import READ_SETTINGS, load_settings
from churnguard.core.paths import Paths


@pytest.fixture
def console_reader(project_runs, settings, test_db):
    with Reader.open(settings, "test", project_runs.paths) as reader:
        yield reader


@pytest.fixture
def project_ids(project_runs):
    done, failed = project_runs.done, project_runs.failed
    return SimpleNamespace(
        training=done.training.run_id,
        scoring=done.scoring.run_id,
        labels=None if done.labels is None else done.labels.run_id,
        failed_training=failed.training.run_id,
    )


@pytest.fixture
def console(project_runs, settings, tmp_path):
    dist = tmp_path / "dist"
    dist.mkdir()
    (dist / "index.html").write_text("<!doctype html><title>console</title>")
    app = create_app(settings=settings, paths=project_runs.paths, database="test", dist=dist)
    yield TestClient(app, base_url="http://127.0.0.1")
    (project_runs.paths.requests_dir / "pending.json").unlink(missing_ok=True)


@pytest.fixture
def offline_app(tmp_path):
    """No database: port 9 refuses at once. For the routes that must work (or fail cleanly) without Postgres."""
    settings = load_settings(
        env_file=tmp_path / "none.env",
        environ={"POSTGRES_DB": "nodb", "CHURNGUARD_READ_PASSWORD": "x", "CHURNGUARD_PG_PORT": "9"},
        required=READ_SETTINGS,
    )
    paths = Paths(work=tmp_path / "work")
    dist = tmp_path / "dist"
    (dist / "assets").mkdir(parents=True)
    (dist / "index.html").write_text("<!doctype html><title>console</title>")
    (dist / "assets" / "app.js").write_text("console.log(1)")
    app = create_app(settings=settings, paths=paths, database="main", dist=dist)
    return SimpleNamespace(client=TestClient(app, base_url="http://127.0.0.1"), paths=paths, dist=dist, app=app)
