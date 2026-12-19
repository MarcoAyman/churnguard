"""What the Run project controls offer, and how long pending.json has waited (live mode only)."""

from __future__ import annotations

from churnguard.core import requests as reqs
from churnguard.core.paths import Paths


def requests_body(paths: Paths) -> dict:
    age = reqs.pending_age_seconds(paths.requests_dir)
    return {
        "pending_age_seconds": None if age is None else round(age, 1),
        "watcher_timeout_seconds": reqs.WATCHER_TIMEOUT_SECONDS,
        "kinds": list(reqs.REQUEST_KINDS),
        "scenarios": list(reqs.SCENARIOS),
        "pace_choices": list(reqs.PACE_CHOICES),
        "default_pace": reqs.DEFAULT_PACE,
        "max_pace_seconds": reqs.MAX_PACE_SECONDS,
    }
