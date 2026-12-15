"""Read-only data access for the dashboard: the read role on the database named by CHURNGUARD_DATABASE
(main or test), run folders under Paths.from_env() (CHURNGUARD_WORK_DIR). A stage file is read only when its
sha256 matches its manifest entry."""

from __future__ import annotations

import json
import os
from functools import cache
from pathlib import Path

import pandas as pd

from churnguard.core.config import READ_SETTINGS, load_settings
from churnguard.core.hashing import sha256_file
from churnguard.core.manifest import read_manifest
from churnguard.core.paths import Paths
from dashboard import layout


class Db:
    def __init__(self, database: str) -> None:
        self.settings = load_settings(required=READ_SETTINGS)  # the dashboard only reads
        self.database = database

    def frame(self, sql: str, params: tuple | dict | None = None) -> pd.DataFrame:
        from churnguard.core.db import connect

        with connect(self.settings, "read", self.settings.database(self.database), autocommit=True) as conn:
            cur = conn.execute(sql, params)
            return pd.DataFrame(cur.fetchall(), columns=[d.name for d in cur.description])

    def one(self, sql: str, params: tuple | dict | None = None):
        frame = self.frame(sql, params)
        return None if frame.empty else frame.iloc[0].to_dict()


@cache
def get_db() -> Db:
    return Db(os.environ.get("CHURNGUARD_DATABASE", "main"))


def paths() -> Paths:
    return Paths.from_env()


RUNS_SQL = """SELECT batch_run_id::text, run_dir, run_type::text, triggered_by::text, status::text, started_at,
       completed_at, failed_stage, failed_step, as_of_date, source_file, rows_received, rows_quarantined,
       customers_scored, onboarding_count, cooldown_skipped, alerts_raised, max_psi, max_psi_feature, duration_seconds
FROM batch_runs WHERE run_dir IS NOT NULL ORDER BY started_at DESC LIMIT %s"""
EVENTS_SQL = """SELECT seq, stage, kind, step, level::text, message, payload, duration_ms, created_at
FROM pipeline_events WHERE batch_run_id = %s ORDER BY seq"""


def recent_runs(db: Db, limit: int) -> pd.DataFrame:
    """Recent runs with run_id = the run folder name (runs/<run_id>/)."""
    frame = db.frame(RUNS_SQL, (limit,))
    frame["run_id"] = frame["run_dir"].str.strip("/").str.split("/").str[-1]
    return frame


def events(db: Db, batch_run_id: str) -> list[dict]:
    return db.frame(EVENTS_SQL, (batch_run_id,)).to_dict("records")


def manifests(run_dir: Path) -> dict[str, dict]:
    out = {}
    for path in sorted(run_dir.glob("stage*/manifest.json")):
        out[path.parent.name] = read_manifest(path)
    return out


def verified_file(run_dir: Path, stage: str, filename: str) -> Path | None:
    """The stage file only when its sha256 equals its manifest entry; else None (the UI says why)."""
    manifest = manifests(run_dir).get(stage)
    if manifest is None:
        return None
    entry = next((o for o in manifest["outputs"] if o.get("kind") == "file" and o.get("path") == filename), None)
    path = run_dir / stage / filename
    if entry is None or not path.exists() or sha256_file(path) != entry["sha256"]:
        return None
    return path


def read_json(path: Path) -> dict:
    return json.loads(path.read_text(encoding=layout.ENCODING))
