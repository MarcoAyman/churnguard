"""The real stack from `make up` on the main database. Run with `make e2e` after `make bootstrap` (a production
model must exist). It presses Run project the way the page does (a request file) and follows the events."""

import time
from datetime import UTC, datetime

import pytest

from churnguard.core.config import load_settings
from churnguard.core.db import connect
from churnguard.core.paths import Paths
from churnguard.core.requests import submit_request

pytestmark = [pytest.mark.e2e, pytest.mark.db]
REQUEST = {"kind": "project", "tune": False, "scenario": "steady", "pace_seconds": 1}
POLL = 1.5  # the page's poll interval (STAGE_PIPELINE_PLAN.md 7.6)


def _poll(conn, sql, params, timeout, every=0.2):
    end = time.time() + timeout
    while time.time() < end:
        row = conn.execute(sql, params).fetchone()
        if row and row[0] is not None:
            return row
        time.sleep(every)
    raise AssertionError(f"timed out after {timeout} s: {sql}")


def test_run_project_through_the_watcher():
    settings, paths = load_settings(), Paths()
    with connect(settings, "read", settings.pg_db, autocommit=True) as conn:
        assert conn.execute("SELECT count(*) FROM model_versions WHERE stage = 'production'").fetchone()[0] == 1, (
            "run make bootstrap first"
        )
        assert conn.execute("SELECT count(*) FROM batch_runs WHERE status = 'running'").fetchone()[0] == 0
        pressed = datetime.now(UTC)
        submit_request(paths.requests_dir, REQUEST)
        run = _poll(
            conn,
            "SELECT batch_run_id::text FROM batch_runs WHERE run_type = 'training' AND started_at >= %s",
            (pressed,),
            timeout=10,
        )[0]
        first = _poll(
            conn,
            "SELECT created_at FROM pipeline_events WHERE batch_run_id = %s AND kind = 'stage_start' "
            "AND stage = 'stage0-ingest'",
            (run,),
            timeout=10,
        )[0]
        assert (first - pressed).total_seconds() <= 3.0, "stage0 RUNNING must show within 3 s"
        seen, last, status = 0, 0, "running"
        end = time.time() + 900
        while time.time() < end:
            rows = conn.execute(
                "SELECT seq, created_at FROM pipeline_events WHERE batch_run_id = %s AND seq > %s ORDER BY seq",
                (run, last),
            ).fetchall()
            now = datetime.now(UTC)
            for seq, created in rows:
                assert (now - created).total_seconds() <= 2.0 + POLL, f"event {seq} reached the reader late"
                last, seen = seq, seen + 1
            status = conn.execute("SELECT status::text FROM batch_runs WHERE batch_run_id = %s", (run,)).fetchone()[0]
            if status != "running":
                break
            time.sleep(POLL)
        assert status == "completed" and seen > 9
        scoring = _poll(
            conn,
            "SELECT batch_run_id::text, status::text FROM batch_runs WHERE run_type = 'scoring' "
            "AND started_at > %s AND status <> 'running' ORDER BY started_at LIMIT 1",
            (pressed,),
            timeout=300,
        )
        assert scoring[1] == "completed"
        scored = conn.execute("SELECT count(*) FROM predictions WHERE batch_run_id = %s", (scoring[0],)).fetchone()[0]
        drift = conn.execute(
            "SELECT count(*) FROM monitor_results WHERE batch_run_id = %s AND monitor = 'data_drift'", (scoring[0],)
        ).fetchone()[0]
        run_dir = conn.execute("SELECT run_dir FROM batch_runs WHERE batch_run_id = %s", (scoring[0],)).fetchone()[0]
    assert scored > 0 and drift == 18
    for stage in ("stage6-batch_scoring", "stage7-monitoring", "stage8-reporting"):
        assert (paths.base / run_dir / stage / "manifest.json").exists(), stage
    assert not (paths.requests_dir / "pending.json").exists()
