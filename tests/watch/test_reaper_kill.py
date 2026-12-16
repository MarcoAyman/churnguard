import os
import signal
import subprocess
import sys
import time

import pytest

from churnguard.core.db import connect
from churnguard.core.paths import Paths
from churnguard.watch import Watcher
from ops_helpers import landed_customers_file

pytestmark = [pytest.mark.db, pytest.mark.data, pytest.mark.slow]


def _wait(predicate, timeout=60.0):
    end = time.time() + timeout
    while time.time() < end:
        value = predicate()
        if value:
            return value
        time.sleep(0.3)
    raise AssertionError("timed out")


def test_kill_mid_run_then_restart_reaps_and_retries(promoted_model, settings, test_db):
    paths = Paths(work=promoted_model.work)
    path = landed_customers_file(settings, paths, as_of="2027-03-01", prefix="KILL", bad_rows=0)
    env = {**os.environ, "CHURNGUARD_WORK_DIR": str(paths.base)}
    proc = subprocess.Popen(
        [sys.executable, "-m", "churnguard", "watch", "--database", "test", "--pace", "3"],
        env=env,
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
    )
    with connect(settings, "read", test_db, autocommit=True) as conn:

        def running():
            return conn.execute(
                "SELECT batch_run_id::text FROM batch_runs WHERE status = 'running' AND source_file LIKE %s",
                (f"%{path.name}",),
            ).fetchone()

        stale = _wait(running)[0]
        proc.send_signal(signal.SIGKILL)
        proc.wait(timeout=10)
        assert path.exists(), "a killed run must leave its file in incoming/"
        w = Watcher(paths=paths, settings=settings, database="test")
        assert w.reap_at_start() == [stale]
        assert w.poll_once() == "file"
        rows = conn.execute(
            "SELECT status::text, failed_step FROM batch_runs WHERE source_file LIKE %s ORDER BY started_at",
            (f"%{path.name}",),
        ).fetchall()
        assert rows[0] == ("failed", "reap")
        retried = conn.execute(
            "SELECT count(*) FROM predictions p JOIN batch_runs r USING (batch_run_id) WHERE r.source_file LIKE %s",
            (f"%{path.name}",),
        ).fetchone()[0]
        assert retried == 186
        assert not path.exists()
