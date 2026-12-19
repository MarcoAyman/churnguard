"""Replay of a finished run (spec section 9). `initial` = the panes before the first event; then one frame per
pipeline event of a stage, in time order, carrying that stage's pane as core.stage_view builds it from the events
so far (and from the stage manifest at its stage_end). Settle frames (event None) close the gap to the recorded
panes, e.g. BLOCKED stages after a failure. The client feeds the frames through the reducer the poller feeds."""

from __future__ import annotations

from datetime import datetime

from churnguard.api.bodies import runs
from churnguard.api.reader import Reader
from churnguard.core.stage_view import build_view, project_views, run_views
from churnguard.core.stages import STAGES, get_stage

STAGE_NAMES = frozenset(s.name for s in STAGES)


class RunStillRunning(RuntimeError):
    pass


def replay_body(reader: Reader, run_id: str) -> dict | None:
    loaded = runs.load(reader, run_id)
    if loaded is None:
        return None
    if loaded.status == "running":
        raise RunStillRunning(run_id)
    if loaded.kind == "project":
        initial = project_views({"run_id": loaded.linked["training"], "manifests": {}, "events": []}, None, None)
        plan = [
            (r, "training" if r.run_id == loaded.linked["training"] else "scoring")
            for r in loaded.refs
            if r.run_id != loaded.linked["labels"]
        ]
    else:
        ref = loaded.refs[0]
        initial = run_views(loaded.kind, {}, [], run_id=ref.run_id)
        plan = [(ref, loaded.kind)]
    panes = [runs.pane(v) for v in initial]
    current = {p["name"]: p for p in panes}
    frames: list[dict] = []
    start: datetime | None = None
    for ref, kind in plan:
        for i, event in enumerate(ref.events):
            if event["stage"] not in STAGE_NAMES:
                continue  # run-level events (reap, registry) change no pane
            at = datetime.fromisoformat(event["created_at"])
            start = at if start is None else start
            manifest = ref.manifests.get(event["stage"]) if event["kind"] == "stage_end" else None
            view = build_view(get_stage(event["stage"]), kind, manifest, ref.events[: i + 1], run_id=ref.run_id)
            body = runs.pane(view)
            current[body["name"]] = body
            frames.append(
                {
                    "t_ms": int((at - start).total_seconds() * 1000),
                    "event": {
                        "run_id": ref.run_id,
                        "seq": event["seq"],
                        "stage": event["stage"],
                        "kind": event["kind"],
                        "step": event["step"],
                        "level": event["level"],
                        "message": event["message"],
                    },
                    "pane": body,
                }
            )
    last = frames[-1]["t_ms"] if frames else 0
    for final in (runs.pane(v) for v in loaded.views):
        if current.get(final["name"]) != final:
            frames.append({"t_ms": last, "event": None, "pane": final})
    return {
        "run_id": run_id,
        "initial": panes,
        "frames": frames,
        "final_status": loaded.status,
        "labels": None if loaded.labels is None else [runs.pane(v) for v in loaded.labels],
    }
