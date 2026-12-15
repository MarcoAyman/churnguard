"""Pure page logic for the Pipeline run page (STAGE_PIPELINE_PLAN.md 7.4 to 7.6). No Streamlit import."""

from __future__ import annotations

from collections.abc import Mapping, Sequence

import pandas as pd

from churnguard.core.stage_view import StageView
from dashboard import layout

RUN_KEYS = ("training", "scoring", "labels", "run")


def poll_interval(status: str | None, *, pending: bool = False) -> float | None:
    """The fragment timer (7.6): only while the shown run is running or pending.json waits for the watcher; a
    finished run never polls. For a Run project, the page passes "running" until project.json says it ended."""
    return layout.POLL_SECONDS if status == "running" or pending else None


def request_notice(pending_age: float | None, *, running: bool) -> str | None:
    """What the page says while landing/requests/pending.json waits for the watcher (7.4)."""
    if pending_age is None:
        return None
    if pending_age <= layout.WATCHER_TIMEOUT_SECONDS:
        return "Requested. Waiting for the watcher to start it."
    return "Request queued behind the running run" if running else "Watcher not responding. Start it: make up"


def pick_run(query: Mapping[str, str], runs: pd.DataFrame, *, running: str | None) -> str | None:
    """The run to open: a known run from ?training= / ?scoring= / ?labels= / ?run=, else the running run, else
    the latest run, else None (no run yet)."""
    known = set(runs["run_id"]) if len(runs) else set()
    for key in RUN_KEYS:
        if query.get(key) in known or (query.get(key) and query.get(key) == running):
            return query[key]
    if running is not None:
        return running
    return None if runs.empty else runs.iloc[0]["run_id"]


def follow_stage(query: Mapping[str, str], views: Sequence[StageView]) -> str | None:
    """The drawer's stage: ?stage= when it is one of the panes, else the running stage, else the failed one,
    else the next waiting stage after a finished one, else the last finished stage, else the first pane."""
    names = [v.name for v in views]
    if query.get("stage") in names:
        return query["stage"]
    for state in ("RUNNING", "FAILED"):
        hit = next((v.name for v in views if v.state == state), None)
        if hit:
            return hit
    done = [v.name for v in views if v.state in ("OK", "WARN", "CRITICAL")]
    waiting = [v.name for v in views if v.state == "WAITING"]
    return waiting[0] if waiting and done else (done[-1] if done else (names[0] if names else None))
