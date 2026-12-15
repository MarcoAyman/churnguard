import re

import yaml

from churnguard.core.paths import REPO_ROOT


def _compose() -> dict:
    return yaml.safe_load((REPO_ROOT / "infra" / "docker-compose.yml").read_text())


def test_compose_services_bind_localhost_only():
    compose = _compose()
    assert compose["name"] == "churnguard-local"
    services = compose["services"]
    assert {"postgres", "mlflow", "watcher", "dashboard", "api"} <= set(services)
    for name, svc in services.items():
        for port in svc.get("ports", []):
            assert str(port).startswith("127.0.0.1:"), (name, port)
    mounts = " ".join(services["watcher"]["volumes"])
    for path in ("./runs:", "./landing:", "./models:", "./data/sim:", "./data/raw:", "./config:", "./tests/golden:"):
        assert path in mounts, path
    for name in ("watcher", "dashboard", "api"):
        assert services[name]["user"] == "${HOST_UID}:${HOST_GID}", name
        assert services[name]["environment"]["CHURNGUARD_PG_HOST"] == "postgres", name


def test_dashboard_and_api_get_only_the_read_role():
    """They read; only the watcher (which writes runs) gets the whole .env."""
    services = _compose()["services"]
    assert services["watcher"]["env_file"] == [".env"]
    for name in ("dashboard", "api"):
        svc = services[name]
        assert "env_file" not in svc, name
        assert set(svc["environment"]) == {
            "POSTGRES_DB",
            "CHURNGUARD_READ_PASSWORD",
            "CHURNGUARD_PG_HOST",
            "CHURNGUARD_PG_PORT",
        }, name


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
    assert "-p churnguard " not in text and "--project-name churnguard " not in text


def test_app_image_skips_secrets_and_row_level_data():
    ignored = set((REPO_ROOT / ".dockerignore").read_text().split())
    assert {".env", ".git", "runs", "landing", "models", "data", "mlartifacts"} <= ignored


def test_the_local_dashboard_has_no_deploy_button():
    """Streamlit reads ./.streamlit/config.toml from its working directory: the repo root (make dashboard) and
    /app in the dashboard container, so the image must copy it."""
    import tomllib

    config = tomllib.loads((REPO_ROOT / ".streamlit" / "config.toml").read_text())
    assert config["client"]["toolbarMode"] == "minimal"
    assert "COPY .streamlit ./.streamlit" in (REPO_ROOT / "infra" / "app.Dockerfile").read_text()
    assert ".streamlit" not in (REPO_ROOT / ".dockerignore").read_text().split()
