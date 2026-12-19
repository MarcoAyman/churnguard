import re

import yaml

from churnguard.core.paths import REPO_ROOT


def _compose() -> dict:
    return yaml.safe_load((REPO_ROOT / "infra" / "docker-compose.yml").read_text())


def test_compose_services_bind_localhost_only():
    compose = _compose()
    assert compose["name"] == "churnguard-local"
    services = compose["services"]
    assert set(services) == {"postgres", "mlflow", "watcher", "api"}  # the Streamlit dashboard service is gone
    for name, svc in services.items():
        for port in svc.get("ports", []):
            assert str(port).startswith("127.0.0.1:"), (name, port)
    mounts = " ".join(services["watcher"]["volumes"])
    for path in ("./runs:", "./landing:", "./models:", "./data/sim:", "./data/raw:", "./config:", "./tests/golden:"):
        assert path in mounts, path
    for name in ("watcher", "api"):
        assert services[name]["user"] == "${HOST_UID}:${HOST_GID}", name
        assert services[name]["environment"]["CHURNGUARD_PG_HOST"] == "postgres", name


def test_the_api_gets_only_the_read_role():
    """The console reads; only the watcher (which writes runs) gets the whole .env."""
    services = _compose()["services"]
    assert services["watcher"]["env_file"] == [".env"]
    svc = services["api"]
    assert "env_file" not in svc
    assert set(svc["environment"]) == {
        "POSTGRES_DB",
        "CHURNGUARD_READ_PASSWORD",
        "CHURNGUARD_PG_HOST",
        "CHURNGUARD_PG_PORT",
    }


def test_the_api_serves_the_console_on_loopback_with_runs_read_only():
    """Spec decision 16: one process on 127.0.0.1:8000. Runs are mounted read-only (the console only reads verified
    stage files); only landing/requests is writable, for the one write route, POST /api/run (pending.json)."""
    svc = _compose()["services"]["api"]
    assert svc["command"][-5:] == ["serve-api", "--host", "0.0.0.0", "--port", "8000"]
    assert svc["ports"] == ["127.0.0.1:8000:8000"]
    volumes = svc["volumes"]
    assert "./runs:/app/runs:ro" in volumes
    assert "./landing/requests:/app/landing/requests" in volumes
    assert not any(v.startswith("./landing:") for v in volumes), volumes
    assert "./models:/app/models:ro" in volumes and "./config:/app/config:ro" in volumes
    assert all(v.endswith(":ro") for v in volumes if not v.startswith("./landing/requests:")), volumes


def test_compose_uses_only_its_own_named_volume():
    """The other ChurnGuard project owns churnguard_pgdata and churnguard_runs; this stack must never name them."""
    compose = _compose()
    assert set(compose.get("volumes", {})) == {"pgdata"}
    text = (REPO_ROOT / "infra" / "docker-compose.yml").read_text()
    assert "churnguard_pgdata" not in text and "churnguard_runs" not in text


def test_makefile_targets():
    text = (REPO_ROOT / "Makefile").read_text()
    for target in (
        "up",
        "watch",
        "dashboard",
        "api",
        "web",
        "web-test",
        "web-check",
        "export",
        "project",
        "score",
        "promote",
        "simulate",
        "bootstrap",
        "test-scenarios",
        "e2e",
        "readme",
    ):
        assert re.search(rf"^{target}:", text, re.M), target
    assert "--promote-when-none" in text
    # make dashboard builds web/ first, then FastAPI serves it
    assert re.search(r"^dashboard: web\b.*\n\t\$\(CG\) serve-api$", text, re.M)
    assert "streamlit" not in text.lower() and "8501" not in text
    assert "-p churnguard " not in text and "--project-name churnguard " not in text


def test_app_image_skips_secrets_and_row_level_data():
    ignored = set((REPO_ROOT / ".dockerignore").read_text().split())
    assert {".env", ".git", "runs", "landing", "models", "data", "mlartifacts"} <= ignored


def test_the_app_image_builds_the_console_in_a_node_stage():
    """make up needs no Node on the host: the image builds web/dist from the locked dependencies and the API serves
    it from /app/web/dist. The host's node_modules and dist never enter the build context."""
    dockerfile = (REPO_ROOT / "infra" / "app.Dockerfile").read_text()
    assert re.search(r"^FROM node:[\w.-]+ AS web$", dockerfile, re.M)
    assert "COPY web/package.json web/package-lock.json ./" in dockerfile and "RUN npm ci" in dockerfile
    assert "COPY --from=web /web/dist ./web/dist" in dockerfile
    assert "streamlit" not in dockerfile.lower() and "dashboard" not in dockerfile
    ignored = set((REPO_ROOT / ".dockerignore").read_text().split())
    assert {"web/node_modules", "web/dist"} <= ignored
