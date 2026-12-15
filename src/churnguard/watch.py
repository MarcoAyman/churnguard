"""The watcher (STAGE_PIPELINE_PLAN.md 7.4, RESTRUCTURE_PLAN.md 5.8). At start it reaps stale runs under the
run lock. Then, once per interval: a pending request first, else the oldest landed file. A duplicate or
unknown file and a bad request move to landing/rejected/ with a reason; no run opens for those. A file whose run
failed moves there too, so it is not run again on every poll."""

from __future__ import annotations

import sys
import time
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import TextIO

from churnguard.core.config import Settings, load_settings
from churnguard.core.events import Event, PgEventSink
from churnguard.core.hashing import sha256_file
from churnguard.core.landing import LandingError, kind_of, move_rejected, next_landed_file, processed_by
from churnguard.core.paths import Paths
from churnguard.core.requests import BadRequest, claim_request
from churnguard.core.runner import (
    RunOptions,
    reject_after_failure,
    run_next_month,
    run_project,
    run_scoring,
    run_training,
)


@dataclass(frozen=True)
class Runners:
    project: Callable = run_project
    training: Callable = run_training
    next_month: Callable = run_next_month
    scoring: Callable = run_scoring


class Watcher:
    def __init__(
        self,
        *,
        paths: Paths,
        settings: Settings | None,
        database: str = "main",
        out: TextIO | None = None,
        pace_seconds: float = 0.0,
        runners: Runners | None = None,
        lock_probe: Callable[[], bool] | None = None,
        processed_by: Callable[[str], str | None] | None = None,
    ) -> None:
        self.paths = paths
        self.settings = settings
        self.database = database
        self.out = out if out is not None else sys.stdout
        self.pace = pace_seconds
        self.runners = runners or Runners()
        self._lock_probe = lock_probe or self._probe_lock
        self._processed_by = processed_by or self._db_processed_by

    # -- database helpers ------------------------------------------------------------------------------------
    def _connect(self, autocommit: bool = True):
        from churnguard.core.db import connect

        self.settings = self.settings or load_settings()
        return connect(self.settings, "app", self.settings.database(self.database), autocommit)

    def _probe_lock(self) -> bool:
        """True when no other process holds the run lock right now."""
        from churnguard.core.db import PgRunStore, RunLocked

        with self._connect() as conn:
            store = PgRunStore(conn)
            try:
                store.acquire_lock()
            except RunLocked:
                return False
            store.release_lock()
            return True

    def _db_processed_by(self, sha256: str) -> str | None:
        with self._connect() as conn:
            return processed_by(conn, sha256)

    # -- the reaper --------------------------------------------------------------------------------------------
    def reap_at_start(self) -> list[str]:
        """Mark every `running` row failed (failed_step reap) when the lock is free; write one critical event
        on each reaped run (seq = max + 1). A live CLI run holds the lock, so it is never touched."""
        from churnguard.core.db import PgRunStore, RunLocked

        with self._connect() as conn:
            store = PgRunStore(conn)
            try:
                store.acquire_lock()
            except RunLocked:
                return []
            try:
                reaped = store.reap_stale()
                sink = PgEventSink(conn)
                for run_id in reaped:
                    seq = conn.execute(
                        "SELECT COALESCE(max(seq), 0) + 1 FROM pipeline_events WHERE batch_run_id = %s", (run_id,)
                    ).fetchone()[0]
                    sink.write(
                        Event(
                            run_id,
                            seq,
                            None,
                            "step",
                            "reap",
                            "critical",
                            f"stale run {run_id[:8]} marked failed at watcher start; "
                            "a file still in landing/incoming/ runs again",
                            {"reaped_batch_run_id": run_id},
                        )
                    )
                    print(f"reaped stale run {run_id[:8]}", file=self.out, flush=True)
                return reaped
            finally:
                store.release_lock()

    # -- one tick ----------------------------------------------------------------------------------------------
    def _options(self, **fields) -> RunOptions:
        return RunOptions(database=self.database, mlflow=True, **fields)

    def poll_once(self) -> str:
        """idle | busy | request | file | rejected"""
        requests_dir = self.paths.requests_dir
        landed = next_landed_file(self.paths.incoming_dir)
        if not (requests_dir / "pending.json").exists() and landed is None:
            return "idle"
        if not self._lock_probe():
            return "busy"
        try:
            claimed = claim_request(requests_dir, self.paths.rejected_dir)
        except BadRequest as exc:
            print(f"request refused: {exc}", file=self.out, flush=True)
            return "rejected"
        if claimed is not None:
            path, req = claimed
            options = self._options(
                tune=req["tune"],
                pace_seconds=req["pace_seconds"],
                scenario=req["scenario"],
                request_file=str(path),
                triggered_by="manual",
                command={"project": "project", "training": "train", "scoring": "score"}[req["kind"]],
            )
            runner = {
                "project": self.runners.project,
                "training": self.runners.training,
                "scoring": self.runners.next_month,
            }[req["kind"]]
            runner(options=options, settings=self.settings, paths=self.paths, out=self.out)
            return "request"
        if landed is None:
            return "idle"
        return self._handle_file(landed)

    def _handle_file(self, path: Path) -> str:
        try:
            kind_of(path)
        except LandingError as exc:
            move_rejected(path, self.paths.rejected_dir, str(exc))
            return "rejected"
        earlier = self._processed_by(sha256_file(path))
        if earlier is not None:
            move_rejected(path, self.paths.rejected_dir, f"duplicate of {earlier}: same sha256, refused")
            return "rejected"
        options = self._options(triggered_by="file_arrival", pace_seconds=self.pace, command="score")
        result = self.runners.scoring(path, options=options, settings=self.settings, paths=self.paths, out=self.out)
        reject_after_failure(path, result, self.paths.rejected_dir)
        return "file"

    def run_forever(self, interval: float = 1.0, max_polls: int | None = None) -> None:
        self.reap_at_start()
        polls = 0
        while max_polls is None or polls < max_polls:
            from churnguard.core.db import RunLocked

            try:
                state = self.poll_once()
            except RunLocked:
                state = "busy"
            except Exception as exc:  # one bad tick must not stop the watcher; the next poll starts afresh
                print(f"watcher error: {type(exc).__name__}: {exc}", file=self.out, flush=True)
                state = "error"
            polls += 1
            if state in ("idle", "busy", "error"):
                time.sleep(interval)
