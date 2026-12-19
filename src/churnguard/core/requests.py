"""The request file. The Pipeline run page creates
landing/requests/pending.json with O_CREAT | O_EXCL (the fixed name is the double-click guard); the watcher
claims it by renaming it, then the runner moves it to runs/<run_id>/request.json."""

from __future__ import annotations

import json
import os
import time
from collections.abc import Mapping
from datetime import UTC, datetime
from pathlib import Path

from churnguard.core.landing import move_rejected

PENDING = "pending.json"
REQUEST_KINDS = ("project", "training", "scoring")
SCENARIOS = ("steady", "data_drift", "silent_decay", "broken_file")
MAX_PACE_SECONDS = 10.0
HALF_WRITTEN_GRACE_SECONDS = 2.0
PACE_CHOICES = (0.0, 1.0, 2.0, 5.0)  # seconds per step offered by the console (Run project slow mode)
DEFAULT_PACE = 2.0
WATCHER_TIMEOUT_SECONDS = 10  # pending.json older than this: the watcher is busy or not running


class RequestExists(RuntimeError):
    pass


class BadRequest(ValueError):
    pass


def validate_request(data: Mapping) -> dict:
    keys = {"kind", "tune", "scenario", "pace_seconds"}
    if not isinstance(data, Mapping) or set(data) != keys:
        raise BadRequest(f"a request has exactly the keys {sorted(keys)}")
    if data["kind"] not in REQUEST_KINDS:
        raise BadRequest(f"kind {data['kind']!r} is not one of {REQUEST_KINDS}")
    if not isinstance(data["tune"], bool):
        raise BadRequest("tune must be true or false")
    if data["scenario"] not in SCENARIOS:
        raise BadRequest(f"scenario {data['scenario']!r} is not one of {SCENARIOS}")
    pace = data["pace_seconds"]
    if isinstance(pace, bool) or not isinstance(pace, int | float) or not 0 <= pace <= MAX_PACE_SECONDS:
        raise BadRequest(f"pace_seconds must be a number from 0 to {MAX_PACE_SECONDS:g}")
    return {"kind": data["kind"], "tune": data["tune"], "scenario": data["scenario"], "pace_seconds": pace}


def submit_request(requests_dir: Path, request: Mapping) -> Path:
    data = validate_request(request)
    requests_dir.mkdir(parents=True, exist_ok=True)
    path = requests_dir / PENDING
    try:
        fd = os.open(path, os.O_CREAT | os.O_EXCL | os.O_WRONLY, 0o644)
    except FileExistsError:
        raise RequestExists("a run is already requested") from None
    with os.fdopen(fd, "w", encoding="utf-8") as handle:
        json.dump(data, handle)
    return path


def pending_age_seconds(requests_dir: Path) -> float | None:
    path = requests_dir / PENDING
    return time.time() - path.stat().st_mtime if path.exists() else None


def claim_request(requests_dir: Path, rejected_dir: Path) -> tuple[Path, dict] | None:
    """(claimed path, request) or None when there is nothing to claim yet. A bad request moves to
    rejected_dir with a reason and raises BadRequest."""
    path = requests_dir / PENDING
    if not path.exists():
        return None
    try:
        raw = json.loads(path.read_text(encoding="utf-8"))
    except json.JSONDecodeError:
        if (pending_age_seconds(requests_dir) or 0) < HALF_WRITTEN_GRACE_SECONDS:
            return None
        raw = None
    claimed = requests_dir / f"claimed-{datetime.now(UTC):%Y%m%d-%H%M%S-%f}.json"
    os.replace(path, claimed)
    try:
        return claimed, validate_request(raw)
    except BadRequest as exc:
        move_rejected(claimed, rejected_dir, f"request refused: {exc}")
        raise
