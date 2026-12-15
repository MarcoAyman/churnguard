import pandas as pd

from churnguard.core.stage_view import StageView
from dashboard import layout
from dashboard.logic import follow_stage, pick_run, poll_interval, request_notice

RUNS = pd.DataFrame(
    {
        "run_id": ["r3", "r2", "r1"],
        "status": ["completed", "completed", "failed"],
        "run_type": ["scoring", "training", "training"],
    }
)


def test_poll_only_while_running():
    assert poll_interval("running") == layout.POLL_SECONDS
    assert poll_interval("completed") is None and poll_interval(None) is None


def test_poll_while_a_request_waits_for_the_watcher():
    assert poll_interval("completed", pending=True) == layout.POLL_SECONDS
    assert poll_interval(None, pending=True) == layout.POLL_SECONDS


def test_request_notices():
    assert request_notice(None, running=False) is None
    assert request_notice(layout.WATCHER_TIMEOUT_SECONDS + 1, running=False) == (
        "Watcher not responding. Start it: make up"
    )
    assert request_notice(layout.WATCHER_TIMEOUT_SECONDS + 1, running=True) == "Request queued behind the running run"
    assert request_notice(0.5, running=False) == "Requested. Waiting for the watcher to start it."


def test_pick_run():
    assert pick_run({"training": "r2"}, RUNS, running=None) == "r2"
    assert pick_run({}, RUNS, running="r9") == "r9"
    assert pick_run({}, RUNS, running=None) == "r3"
    assert pick_run({"run": "nope"}, RUNS, running=None) == "r3"
    assert pick_run({}, RUNS.iloc[0:0], running=None) is None


def test_follow_stage():
    views = [
        StageView("stage0-ingest", 0, "OK", "r"),
        StageView("stage1-data_cleaning", 1, "RUNNING", "r"),
        StageView("stage2-eda", 2, "WAITING", "r"),
    ]
    assert follow_stage({"stage": "stage2-eda"}, views) == "stage2-eda"
    assert follow_stage({}, views) == "stage1-data_cleaning"
    views[1].state = "FAILED"
    assert follow_stage({}, views) == "stage1-data_cleaning"
    views[1].state = "OK"
    assert follow_stage({}, views) == "stage2-eda"
