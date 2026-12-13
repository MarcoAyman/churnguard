"""Repo paths, the work folder for run outputs, and the run id rule (STAGE_PIPELINE_PLAN.md 2.2)."""

from __future__ import annotations

import os
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path

from churnguard.core.stages import RUN_KINDS

REPO_ROOT = Path(__file__).resolve().parents[3]


@dataclass(frozen=True)
class Paths:
    """`repo` holds code, config, golden files and the raw data. `work` holds what runs write (runs/,
    models/registry/, mlartifacts/); it defaults to the repo, and tests point it at a temporary folder."""

    repo: Path = REPO_ROOT
    work: Path | None = None

    @property
    def base(self) -> Path:
        return self.work if self.work is not None else self.repo

    @property
    def config_dir(self) -> Path:
        return self.repo / "config"

    @property
    def model_config(self) -> Path:
        return self.config_dir / "model.yaml"

    @property
    def migrations_dir(self) -> Path:
        return self.repo / "db" / "migrations"

    @property
    def golden_dir(self) -> Path:
        return self.repo / "tests" / "golden"

    @property
    def runs_dir(self) -> Path:
        return self.base / "runs"

    @property
    def registry_dir(self) -> Path:
        return self.base / "models" / "registry"

    @property
    def mlartifacts_dir(self) -> Path:
        return self.base / "mlartifacts"

    @classmethod
    def from_env(cls) -> Paths:
        """Work folder from CHURNGUARD_WORK_DIR (tests, the dashboard and the watcher container), else the repo."""
        work = os.environ.get("CHURNGUARD_WORK_DIR")
        return cls(work=Path(work) if work else None)

    @property
    def pipeline_config(self) -> Path:
        return self.config_dir / "pipeline.yaml"

    @property
    def offers_config(self) -> Path:
        return self.config_dir / "offers.yaml"

    @property
    def landing_dir(self) -> Path:
        return self.base / "landing"

    @property
    def incoming_dir(self) -> Path:
        return self.landing_dir / "incoming"

    @property
    def rejected_dir(self) -> Path:
        return self.landing_dir / "rejected"

    @property
    def requests_dir(self) -> Path:
        return self.landing_dir / "requests"

    def processed_dir(self, run_id: str) -> Path:
        return self.landing_dir / "processed" / run_id

    @property
    def sim_dir(self) -> Path:
        return self.base / "data" / "sim"

    def run_dir(self, run_id: str) -> Path:
        return self.runs_dir / run_id

    def stage_dir(self, run_id: str, stage_name: str) -> Path:
        return self.run_dir(run_id) / stage_name

    def rel(self, path: Path) -> str:
        """Path as manifests write it: relative to the work base, else to the repo, else absolute."""
        resolved = Path(path).resolve()
        for root in (self.base, self.repo):
            try:
                return resolved.relative_to(Path(root).resolve()).as_posix()
            except ValueError:
                continue
        return resolved.as_posix()


def make_run_id(kind: str, batch_run_id: str, when: datetime) -> str:
    """`<UTC yyyymmdd-hhmmss>_<kind>_<first 8 chars of batch_run_id>`."""
    if kind not in RUN_KINDS:
        raise ValueError(f"unknown run kind {kind!r}")
    if when.tzinfo is None:
        raise ValueError("run ids use UTC: pass a timezone-aware datetime")
    return f"{when.astimezone(UTC):%Y%m%d-%H%M%S}_{kind}_{str(batch_run_id)[:8]}"
