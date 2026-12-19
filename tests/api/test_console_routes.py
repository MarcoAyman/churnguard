"""Routes: offline ones (no Postgres) first, then each GET route against the test database."""

import json

import pytest
from fastapi.testclient import TestClient

from churnguard.core import requests as reqs

GOOD = {"kind": "project", "tune": False, "scenario": "steady", "pace_seconds": 2}


def test_requests_body_without_a_database(offline_app):
    r = offline_app.client.get("/api/requests")
    assert r.status_code == 200 and r.headers["cache-control"] == "no-store"
    assert r.json() == {
        "pending_age_seconds": None,
        "watcher_timeout_seconds": reqs.WATCHER_TIMEOUT_SECONDS,
        "kinds": list(reqs.REQUEST_KINDS),
        "scenarios": list(reqs.SCENARIOS),
        "pace_choices": list(reqs.PACE_CHOICES),
        "default_pace": reqs.DEFAULT_PACE,
        "max_pace_seconds": reqs.MAX_PACE_SECONDS,
    }


def test_post_run_writes_the_request_file_once(offline_app):
    client, pending = offline_app.client, offline_app.paths.requests_dir / reqs.PENDING
    r = client.post("/api/run", json=GOOD)
    assert r.status_code == 202 and r.json() == {"requested": True}
    assert json.loads(pending.read_text()) == GOOD
    again = client.post("/api/run", json=GOOD)
    assert again.status_code == 409 and again.json()["detail"] == "a run is already requested"
    assert client.get("/api/requests").json()["pending_age_seconds"] >= 0


def test_post_run_refuses_bad_bodies(offline_app):
    client = offline_app.client
    assert client.post("/api/run", json={**GOOD, "kind": "delete"}).status_code == 400
    assert client.post("/api/run", json=[1]).status_code == 400
    form = client.post("/api/run", data={"kind": "project"})
    assert form.status_code == 415
    assert not (offline_app.paths.requests_dir / reqs.PENDING).exists()


def test_other_hosts_are_refused(offline_app):
    evil = TestClient(offline_app.app, base_url="http://attacker.example")
    assert evil.get("/api/requests").status_code == 400
    assert evil.post("/api/run", json=GOOD).status_code == 400


def test_health_and_reads_without_a_database(offline_app):
    health = offline_app.client.get("/api/health").json()
    assert health["ok"] is True and health["database"] == "unavailable" and health["model"] is None
    r = offline_app.client.get("/api/overview")
    assert r.status_code == 503 and r.json()["detail"] == "database: DatabaseUnavailable"


def test_spa_fallback_and_unknown_api_paths(offline_app):
    client = offline_app.client
    assert "<title>console</title>" in client.get("/").text
    assert client.get("/assets/app.js").text == "console.log(1)"
    assert "<title>console</title>" in client.get("/run/anything").text
    assert "<title>console</title>" in client.get("/..%2f..%2fetc/passwd").text
    assert client.get("/api/nope").status_code == 404
    assert client.post("/api/nope").status_code == 404


def test_missing_web_build_answers_503(offline_app):
    (offline_app.dist / "index.html").unlink()
    r = offline_app.client.get("/")
    assert r.status_code == 503 and "make web" in r.text


ROUTES = (
    "/api/overview",
    "/api/runs",
    "/api/training",
    "/api/eda",
    "/api/model",
    "/api/risk",
    "/api/trend",
    "/api/monitoring",
    "/api/cohorts",
    "/api/db/schema",
)


@pytest.mark.db
@pytest.mark.data
@pytest.mark.parametrize("url", ROUTES)
def test_every_read_route_answers(console, url):
    r = console.get(url)
    assert r.status_code == 200, r.text
    assert r.headers["cache-control"] == "no-store"


@pytest.mark.db
@pytest.mark.data
def test_run_routes(console, project_ids):
    assert console.get(f"/api/runs/{project_ids.training}").json()["kind"] == "project"
    assert console.get(f"/api/runs/{project_ids.training}/replay").json()["run_id"] == project_ids.training
    assert console.get("/api/runs/20990101-000000_training_00000000").status_code == 404
    assert console.get("/api/runs/20990101-000000_training_00000000/replay").status_code == 404


@pytest.mark.db
@pytest.mark.data
def test_db_routes(console):
    assert console.get("/api/db/predictions?limit=3").json()["limit"] == 3
    assert console.get("/api/db/pg_authid").status_code == 404
    assert console.get("/api/db/predictions?limit=0").status_code == 400
    assert console.get("/api/db/predictions?run=x").status_code == 400
    assert console.get("/api/lineage/-1").status_code == 404
    assert console.get("/api/lineage/abc").status_code == 422


@pytest.mark.db
@pytest.mark.data
def test_health_names_the_production_model(console):
    body = console.get("/api/health").json()
    assert body["ok"] and body["database"] == "ok" and body["model"]["version"].startswith("v")
