"""pipeline_events: stage_start, one step event per step, stage_end (STAGE_PIPELINE_PLAN.md 6.2).

PgEventSink writes on the run's autocommit connection, so events survive a stage whose data transaction
rolls back. MemoryEventSink keeps events in a list for tests.
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from typing import Protocol

from psycopg.types.json import Jsonb

from churnguard.core.manifest import to_jsonable
from churnguard.core.stages import get_stage

EVENT_KINDS = ("stage_start", "step", "stage_end")
EVENT_LEVELS = ("info", "ok", "warn", "critical", "error")
PAYLOAD_CAP_BYTES = 32 * 1024


@dataclass(frozen=True)
class Event:
    batch_run_id: str | None
    seq: int | None
    stage: str | None
    kind: str
    step: str | None
    level: str
    message: str
    payload: dict = field(default_factory=dict)
    duration_ms: int | None = None
    model_version_id: int | None = None


class EventSink(Protocol):
    def write(self, event: Event) -> None: ...


class MemoryEventSink:
    def __init__(self) -> None:
        self.events: list[Event] = []

    def write(self, event: Event) -> None:
        self.events.append(event)


class PgEventSink:
    def __init__(self, conn) -> None:
        if not conn.autocommit:
            raise ValueError("PgEventSink needs an autocommit connection")
        self.conn = conn

    def write(self, event: Event) -> None:
        self.conn.execute(
            "INSERT INTO pipeline_events (batch_run_id, model_version_id, seq, stage, kind, step, level, message, "
            "payload, duration_ms) VALUES (%s, %s, %s, %s, %s, %s, %s::event_level, %s, %s, %s)",
            (
                event.batch_run_id,
                event.model_version_id,
                event.seq,
                event.stage,
                event.kind,
                event.step,
                event.level,
                event.message[:2000],
                Jsonb(event.payload),
                event.duration_ms,
            ),
        )


def cap_payload(payload: dict, cap: int = PAYLOAD_CAP_BYTES) -> dict:
    safe = to_jsonable(payload)
    size = len(json.dumps(safe, ensure_ascii=False).encode("utf-8"))
    if size <= cap:
        return safe
    return {"truncated": True, "original_bytes": size, "keys": sorted(safe)[:100]}


def manifest_payload(manifest: dict) -> dict:
    """The stage_end payload: the manifest without decisions and checks, capped at 32 KB."""
    return cap_payload({k: v for k, v in manifest.items() if k not in ("decisions", "checks")})


class EventWriter:
    """Numbers events per run (seq) and checks step names against core/stages.py."""

    def __init__(self, sink: EventSink, batch_run_id: str) -> None:
        self.sink = sink
        self.batch_run_id = batch_run_id
        self._seq = 0

    def _emit(
        self,
        *,
        stage: str | None,
        kind: str,
        step: str | None,
        level: str,
        message: str,
        payload: dict | None = None,
        duration_ms: int | None = None,
        model_version_id: int | None = None,
    ) -> Event:
        if kind not in EVENT_KINDS:
            raise ValueError(f"unknown event kind {kind!r}")
        if level not in EVENT_LEVELS:
            raise ValueError(f"unknown event level {level!r}")
        self._seq += 1
        event = Event(
            self.batch_run_id,
            self._seq,
            stage,
            kind,
            step,
            level,
            message,
            cap_payload(payload or {}),
            duration_ms,
            model_version_id,
        )
        self.sink.write(event)
        return event

    def stage_start(self, stage: str, message: str) -> Event:
        get_stage(stage)
        return self._emit(stage=stage, kind="stage_start", step=None, level="info", message=message)

    def step(
        self,
        stage: str,
        step: str,
        level: str,
        message: str,
        payload: dict | None = None,
        duration_ms: int | None = None,
    ) -> Event:
        if step not in get_stage(stage).steps:
            raise ValueError(f"{step!r} is not a step of {stage}")
        return self._emit(
            stage=stage, kind="step", step=step, level=level, message=message, payload=payload, duration_ms=duration_ms
        )

    def stage_end(self, stage: str, level: str, message: str, manifest: dict, duration_ms: int | None) -> Event:
        return self._emit(
            stage=stage,
            kind="stage_end",
            step=None,
            level=level,
            message=message,
            payload=manifest_payload(manifest),
            duration_ms=duration_ms,
        )

    def registry(self, stage: str, model_version_id: int, message: str, payload: dict) -> Event:
        return self._emit(
            stage=stage,
            kind="step",
            step="registry",
            level="info",
            message=message,
            payload=payload,
            model_version_id=model_version_id,
        )

    def reap(self, reaped_batch_run_id: str) -> Event:
        return self._emit(
            stage=None,
            kind="step",
            step="reap",
            level="critical",
            message=f"stale run {reaped_batch_run_id[:8]} reaped: its process ended before closing it",
            payload={"reaped_batch_run_id": reaped_batch_run_id},
        )
