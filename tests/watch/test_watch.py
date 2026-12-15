import io
import json
from types import SimpleNamespace

import pytest

from churnguard.core.paths import Paths
from churnguard.core.requests import submit_request
from churnguard.watch import Runners, Watcher

GOOD = {"kind": "project", "tune": True, "scenario": "data_drift", "pace_seconds": 2}


class Calls:
    def __init__(self):
        self.calls = []

    def runners(self):
        def record(name):
            def f(*args, **kwargs):
                self.calls.append((name, args, kwargs))
                return type("R", (), {"exit_code": 0, "status": "completed"})()

            return f

        return Runners(
            project=record("project"),
            training=record("training"),
            next_month=record("next_month"),
            scoring=record("scoring"),
        )


def _watcher(tmp_path, calls, processed=None):
    return Watcher(
        paths=Paths(work=tmp_path),
        settings=None,
        runners=calls.runners(),
        lock_probe=lambda: True,
        processed_by=lambda sha: processed,
    )


def test_idle_when_nothing_waits(tmp_path):
    assert _watcher(tmp_path, Calls()).poll_once() == "idle"


def test_a_request_starts_its_run_with_its_options(tmp_path):
    calls = Calls()
    submit_request(Paths(work=tmp_path).requests_dir, GOOD)
    assert _watcher(tmp_path, calls).poll_once() == "request"
    name, _, kwargs = calls.calls[0]
    options = kwargs["options"] if "options" in kwargs else calls.calls[0][1][0]
    assert name == "project" and options.tune and options.scenario == "data_drift" and options.pace_seconds == 2
    assert options.request_file.endswith(".json") and options.triggered_by == "manual"


def test_a_landed_file_starts_a_file_arrival_run(tmp_path):
    calls = Calls()
    paths = Paths(work=tmp_path)
    paths.incoming_dir.mkdir(parents=True)
    (paths.incoming_dir / "customers_2027-01-19.csv").write_text("CustomerID\nA\n")
    assert _watcher(tmp_path, calls).poll_once() == "file"
    name, args, kwargs = calls.calls[0]
    assert name == "scoring" and args[0].name == "customers_2027-01-19.csv"
    assert kwargs["options"].triggered_by == "file_arrival"


def test_a_duplicate_file_is_refused_without_a_run(tmp_path):
    calls = Calls()
    paths = Paths(work=tmp_path)
    paths.incoming_dir.mkdir(parents=True)
    (paths.incoming_dir / "customers_2027-01-19.csv").write_text("CustomerID\nA\n")
    w = _watcher(tmp_path, calls, processed="runs/20270119-101500_scoring_51aa0f3c/")
    assert w.poll_once() == "rejected" and calls.calls == []
    reason = (paths.rejected_dir / "customers_2027-01-19.csv.reason.txt").read_text()
    assert "duplicate of runs/20270119-101500_scoring_51aa0f3c/" in reason


def test_an_unknown_file_name_is_refused(tmp_path):
    paths = Paths(work=tmp_path)
    paths.incoming_dir.mkdir(parents=True)
    (paths.incoming_dir / "orders.csv").write_text("x")
    assert _watcher(tmp_path, Calls()).poll_once() == "rejected"


def test_a_failed_run_moves_its_file_to_rejected_and_the_next_poll_is_idle(tmp_path):
    paths = Paths(work=tmp_path)
    paths.incoming_dir.mkdir(parents=True)
    landed = paths.incoming_dir / "customers_2027-01-19.csv"
    landed.write_text("CustomerID\nA\n")
    runs = []

    def failing(path, **kwargs):
        runs.append(path)
        return SimpleNamespace(
            run_id="20270119-101500_scoring_51aa0f3c", status="failed", failed_stage="stage6-batch_scoring", exit_code=1
        )

    w = Watcher(
        paths=paths,
        settings=None,
        runners=Runners(scoring=failing),
        lock_probe=lambda: True,
        processed_by=lambda sha: None,
    )
    assert w.poll_once() == "file" and not landed.exists()
    reason = (paths.rejected_dir / "customers_2027-01-19.csv.reason.txt").read_text()
    assert "run 20270119-101500_scoring_51aa0f3c failed at stage6-batch_scoring" in reason
    assert "land the file again" in reason
    assert w.poll_once() == "idle" and len(runs) == 1


def test_a_poll_error_is_printed_and_the_loop_keeps_going(tmp_path, monkeypatch):
    out = io.StringIO()
    w = Watcher(paths=Paths(work=tmp_path), settings=None, out=out, lock_probe=lambda: True)
    monkeypatch.setattr(w, "reap_at_start", lambda: [])
    states = iter([RuntimeError("database went away"), "idle"])

    def poll():
        state = next(states)
        if isinstance(state, Exception):
            raise state
        return state

    monkeypatch.setattr(w, "poll_once", poll)
    w.run_forever(interval=0, max_polls=2)
    assert "database went away" in out.getvalue()


def test_busy_while_another_run_holds_the_lock(tmp_path):
    calls = Calls()
    submit_request(Paths(work=tmp_path).requests_dir, GOOD)
    w = Watcher(
        paths=Paths(work=tmp_path),
        settings=None,
        runners=calls.runners(),
        lock_probe=lambda: False,
        processed_by=lambda sha: None,
    )
    assert w.poll_once() == "busy" and calls.calls == []
    assert json.loads((Paths(work=tmp_path).requests_dir / "pending.json").read_text())["kind"] == "project"


@pytest.mark.db
def test_reap_at_start_marks_running_rows_failed_with_an_event(settings, test_db, tmp_path):
    from churnguard.core.db import connect

    with connect(settings, "app", test_db, autocommit=True) as conn:
        stale = str(
            conn.execute(
                "INSERT INTO batch_runs (run_type, triggered_by) VALUES ('scoring', "
                "'file_arrival') RETURNING batch_run_id"
            ).fetchone()[0]
        )
        conn.execute(
            "INSERT INTO pipeline_events (batch_run_id, seq, stage, kind, level, message) VALUES "
            "(%s, 1, 'stage6-batch_scoring', 'stage_start', 'info', 'started')",
            (stale,),
        )
    w = Watcher(paths=Paths(work=tmp_path), settings=settings, database="test")
    assert w.reap_at_start() == [stale]
    with connect(settings, "read", test_db) as conn:
        assert conn.execute(
            "SELECT status::text, failed_step FROM batch_runs WHERE batch_run_id = %s", (stale,)
        ).fetchone() == ("failed", "reap")
        assert conn.execute(
            "SELECT seq, step, level::text FROM pipeline_events WHERE batch_run_id = %s ORDER BY seq DESC LIMIT 1",
            (stale,),
        ).fetchone() == (2, "reap", "critical")
