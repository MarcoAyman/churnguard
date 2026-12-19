"""Settings from the environment and .env, and the model config (config/model.yaml)."""

from __future__ import annotations

import copy
import os
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path

import yaml
from dotenv import dotenv_values

from churnguard.core.hashing import sha256_json
from churnguard.core.paths import REPO_ROOT
from churnguard.core.stages import stages_for

ROLE_APP = "churnguard_app"
ROLE_READ = "churnguard_read"
REQUIRED_SETTINGS = (
    "POSTGRES_USER",
    "POSTGRES_PASSWORD",
    "POSTGRES_DB",
    "CHURNGUARD_APP_PASSWORD",
    "CHURNGUARD_READ_PASSWORD",
)
# The API container (it serves the console) only reads: it gets the database name and the read password, nothing else.
READ_SETTINGS = ("POSTGRES_DB", "CHURNGUARD_READ_PASSWORD")


class SettingsError(RuntimeError):
    pass


class ConfigError(RuntimeError):
    pass


@dataclass(frozen=True)
class Settings:
    pg_host: str
    pg_port: int
    pg_db: str
    admin_user: str
    admin_password: str
    app_password: str
    read_password: str
    mlflow_uri: str
    app_user: str = ROLE_APP
    read_user: str = ROLE_READ

    @property
    def test_db(self) -> str:
        return f"{self.pg_db}_test"

    @property
    def golden_db(self) -> str:
        return f"{self.pg_db}_golden"

    def database(self, which: str) -> str:
        names = {"main": self.pg_db, "test": self.test_db, "golden": self.golden_db}
        if which not in names:
            raise ValueError(f"unknown database {which!r}; one of main, test, golden")
        return names[which]

    def secrets(self) -> tuple[str, ...]:
        return tuple(s for s in (self.admin_password, self.app_password, self.read_password) if s)


def load_settings(
    env_file: Path | None = None, environ: Mapping[str, str] | None = None, required: Sequence[str] = REQUIRED_SETTINGS
) -> Settings:
    """Environment variables win; `.env` fills only what the environment lacks. required=READ_SETTINGS for a
    read-only process: the admin and app passwords may then be absent, and connecting as those roles fails."""
    env = dict(os.environ if environ is None else environ)
    path = REPO_ROOT / ".env" if env_file is None else Path(env_file)
    if path.exists():
        for key, value in dotenv_values(path).items():
            if value is not None and key not in env:
                env[key] = value
    missing = [k for k in required if not env.get(k)]
    if missing:
        raise SettingsError(f"missing settings {missing}: run `make env` (writes .env), then `make up`")
    return Settings(
        pg_host=env.get("CHURNGUARD_PG_HOST", "127.0.0.1"),
        pg_port=int(env.get("CHURNGUARD_PG_PORT", "54101")),
        pg_db=env["POSTGRES_DB"],
        admin_user=env.get("POSTGRES_USER", ""),
        admin_password=env.get("POSTGRES_PASSWORD", ""),
        app_password=env.get("CHURNGUARD_APP_PASSWORD", ""),
        read_password=env["CHURNGUARD_READ_PASSWORD"],
        mlflow_uri=env.get("MLFLOW_TRACKING_URI", "http://127.0.0.1:5000"),
    )


def deep_merge(base: Mapping, override: Mapping) -> dict:
    """New dict: nested mappings merged key by key, every other value replaced."""
    out = copy.deepcopy(dict(base))
    for key, value in override.items():
        if isinstance(value, Mapping) and isinstance(out.get(key), Mapping):
            out[key] = deep_merge(out[key], value)
        else:
            out[key] = copy.deepcopy(value)
    return out


@dataclass(frozen=True)
class ModelConfig:
    data: dict
    path: Path

    @property
    def config_sha256(self) -> str:
        return sha256_json(self.data)

    @property
    def mapping(self) -> dict:
        return self.data["mapping"]

    def section(self, name: str) -> dict:
        if name not in self.data:
            raise KeyError(f"config/model.yaml has no section {name!r}")
        return self.data[name]

    def section_sha256(self, name: str) -> str:
        return sha256_json(self.section(name))


def load_model_config(path: Path | None = None, overrides: Mapping | None = None) -> ModelConfig:
    path = REPO_ROOT / "config" / "model.yaml" if path is None else Path(path)
    data = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
    if overrides:
        data = deep_merge(data, overrides)
    required = ["mapping", *(s.name for s in stages_for("training"))]
    missing = [k for k in required if k not in data]
    if missing:
        raise ConfigError(f"{path} lacks sections {missing}")
    return ModelConfig(data=data, path=path)


PIPELINE_SECTIONS = ("stage6-batch_scoring", "stage7-monitoring", "stage8-reporting", "simulator")


def load_pipeline_config(path: Path | None = None, overrides: Mapping | None = None) -> ModelConfig:
    """config/pipeline.yaml as a ModelConfig (same section and sha256 helpers); sections are checked."""
    path = REPO_ROOT / "config" / "pipeline.yaml" if path is None else Path(path)
    data = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
    if overrides:
        data = deep_merge(data, overrides)
    missing = [k for k in PIPELINE_SECTIONS if k not in data]
    if missing:
        raise ConfigError(f"{path} lacks sections {missing}")
    return ModelConfig(data=data, path=path)
