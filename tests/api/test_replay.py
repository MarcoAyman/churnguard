"""Replay: applying every frame to `initial` gives the recorded panes; frames follow the events in order."""

import pytest

from churnguard.api.bodies import replay, runs

pytestmark = [pytest.mark.db, pytest.mark.data]


def _apply(body):
    panes = {p["name"]: p for p in body["initial"]}
    for frame in body["frames"]:
        panes[frame["pane"]["name"]] = frame["pane"]
    return [panes[p["name"]] for p in body["initial"]]


def test_project_replay_ends_in_the_recorded_panes(console_reader, project_ids):
    body = replay.replay_body(console_reader, project_ids.training)
    detail = runs.run_detail(console_reader, project_ids.training)
    assert [p["state"] for p in body["initial"]] == ["WAITING"] * 9
    assert _apply(body) == detail["stages"]
    assert body["final_status"] == "completed" and body["labels"] == detail["labels"]


def test_frames_are_in_time_order_and_name_their_event(console_reader, project_ids):
    body = replay.replay_body(console_reader, project_ids.training)
    times = [f["t_ms"] for f in body["frames"]]
    assert times == sorted(times) and times[0] == 0
    events = [f["event"] for f in body["frames"] if f["event"] is not None]
    assert {e["kind"] for e in events} == {"stage_start", "step", "stage_end"}
    first_start = next(f for f in body["frames"] if f["event"] and f["event"]["kind"] == "stage_start")
    assert first_start["pane"]["state"] == "RUNNING"


def test_failed_project_replay_settles_the_blocked_panes(console_reader, project_ids):
    body = replay.replay_body(console_reader, project_ids.failed_training)
    assert [p["state"] for p in _apply(body)][6:] == ["BLOCKED"] * 3
    assert body["frames"][-1]["event"] is None  # a settle frame: the blocked panes had no event


def test_unknown_run_is_none(console_reader):
    assert replay.replay_body(console_reader, "20990101-000000_training_00000000") is None
