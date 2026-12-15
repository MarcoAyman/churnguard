"""The Pipeline run page's model (STAGE_PIPELINE_PLAN.md 7.3): one StageView per stage, built only from stage
manifests (finished stages), pipeline_events (the running stage) and the stage contract in core/stages.py (what a
stage that has not started will read and write). Pure; dashboard/components only draws it.

A finished pane shows what the stage read (path or table, and the stage that produced it), its steps, its
measures and decisions, its outputs with their run paths, and the handoff to the next stage."""

from __future__ import annotations

import json
import re
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field

from churnguard.core.render import STATE_LABEL, _db_text, _file_text, fmt_duration, fmt_int, summary_lines
from churnguard.core.stages import STAGES, StageSpec, get_stage, stages_for, steps_for

RUN_FILE = re.compile(r"^stage[0-8]-[a-z_]+/[^/]+$")
STAGE_IN_PATH = re.compile(r"(?:^|/)(stage[0-8]-[a-z_]+)/")
# Inputs outside the run folder (design check 4) plus config/ (conflict 3). tests/golden/ is not listed: stage 5
# compares against the golden file but does not record it as an input.
OUTSIDE = ("data/raw/", "landing/", "models/registry/", "config/")
SOURCES = (
    ("data/raw/", "the raw dataset"),
    ("landing/", "the landing folder (simulator or file drop)"),
    ("models/registry/", "stage5-evaluation_registry (registry copy)"),
    ("config/", "config"),
)
TABLE = re.compile(r"^[a-z_]+$")
EVENT_STATUS = {"ok": "ok", "info": "skipped", "warn": "warn", "critical": "critical", "error": "failed"}
NOT_IN_RUN = "NOT IN RUN"  # the run ended without starting this stage (e.g. --to N): neutral, not waiting
NO_MANIFEST = "no manifest written: the run ended before this stage finished"


@dataclass
class StageView:
    name: str
    number: int
    state: str  # WAITING RUNNING OK WARN CRITICAL FAILED BLOCKED, or NOT IN RUN for a finished run
    run_id: str | None
    steps: list[dict] = field(default_factory=list)  # name, status, detail
    inputs: list[str] = field(default_factory=list)
    measures: list[tuple[str, object]] = field(default_factory=list)
    decisions: list[str] = field(default_factory=list)
    outputs: list[str] = field(default_factory=list)
    handoff: list[str] = field(default_factory=list)
    error: str | None = None
    blocked_by: str | None = None
    duration_ms: int | None = None
    warnings: list[str] = field(default_factory=list)
    will_read: list[str] = field(default_factory=list)  # contract, for a stage that has no manifest yet
    will_write: list[str] = field(default_factory=list)


def producer_of(entry: Mapping, reader: StageSpec) -> str:
    """The stage (or source) that produced an input: the stage folder in a run path, the registry copy, the
    landing folder, or for a table the last earlier stage whose contract writes it."""
    if entry.get("kind") == "db":
        table = entry.get("table", "")
        writers = [s for s in STAGES if table in s.db_writes]
        before = [s for s in writers if s.number < reader.number]
        if before:
            return before[-1].name
        if writers:
            return f"{writers[0].name} (earlier runs)"
        return "database view" if table.startswith("v_") else "database"
    path = entry.get("path", "")
    hit = STAGE_IN_PATH.search(path)
    if hit:
        return hit.group(1)
    return next((label for prefix, label in SOURCES if path.startswith(prefix)), "outside the run")


def fmt_value(value: object) -> str:
    if isinstance(value, bool) or value is None or isinstance(value, str):
        return str(value)
    if isinstance(value, int):
        return fmt_int(value)
    if isinstance(value, float):
        if value != 0 and abs(value) < 0.001:
            return f"{value:.3g}"
        text = f"{value:,.4f}".rstrip("0").rstrip(".")
        return text if text not in ("", "-0") else "0"
    return json.dumps(value, default=str)


def _partition(manifest: Mapping) -> tuple[list[str], list[str], str | None]:
    """INPUT, handoff and error lines from core.render.summary_lines (same text as the terminal)."""
    groups: dict[str, list[str]] = {"input": [], "next": [], "error": []}
    current = None
    for line in summary_lines(dict(manifest)):
        label, text = line[2:9].strip(), line[10:]
        if label:
            current = label
        if current in groups:
            groups[current].append(text)
    error = groups["error"][0] if groups["error"] else None
    return groups["input"], groups["next"], error


def _output_lines(manifest: Mapping) -> list[str]:
    """One line per output: stage files with their run path (primary first), tables with +rows, external
    copies with their role. A failed stage's outputs are marked partial."""
    stage = manifest["stage"]
    mark = "partial: " if manifest.get("status") == "failed" else ""
    outputs = manifest.get("outputs", [])
    own = [o for o in outputs if o["kind"] == "file" and o.get("role") not in ("copy", "moved")]
    own.sort(key=lambda o: not o.get("primary"))
    lines = [_file_text(o, prefix=f"{stage}/") for o in own]
    lines += [_db_text(o) for o in outputs if o["kind"] == "db"]
    external = [o for o in outputs if o["kind"] == "file" and o.get("role") in ("copy", "moved")]
    lines += [f"{o['path']} ({o['role']})" for o in external]
    return [f"{mark}{line}" for line in lines]


def build_view(
    spec: StageSpec,
    kind: str,
    manifest: Mapping | None,
    events: Sequence[Mapping],
    *,
    run_id: str | None,
    blocked_by: str | None = None,
    finished: bool = False,
) -> StageView:
    """finished: the run has ended (batch_runs.status is not running). Then a stage that never started is NOT IN
    RUN (not WAITING), and a stage that started but wrote no manifest is FAILED with NO_MANIFEST (not RUNNING)."""
    planned = steps_for(spec, kind)
    view = StageView(spec.name, spec.number, "WAITING", run_id)
    if manifest is not None:
        view.state = "FAILED" if manifest["status"] == "failed" else STATE_LABEL[manifest["level"]]
        done = {s["name"]: s for s in manifest.get("steps", [])}
        view.steps = [
            {
                "name": n,
                "status": done[n]["status"] if n in done else "not run",
                "detail": done[n]["detail"] if n in done else "",
            }
            for n in planned
        ]
        inputs, view.handoff, view.error = _partition(manifest)
        view.inputs = [
            f"{text}   from {producer_of(entry, spec)}"
            for text, entry in zip(inputs, manifest.get("inputs", []), strict=False)
        ]
        view.outputs = _output_lines(manifest)
        view.measures = list(manifest.get("metrics", {}).items())
        view.decisions = [
            f"{d['subject']}: {d['decision']}" + (f" ({d['evidence']})" if d.get("evidence") else "")
            for d in manifest.get("decisions", [])
        ]
        view.duration_ms = manifest.get("duration_ms")
        view.warnings = list(manifest.get("warnings", []))
        return view
    if blocked_by is not None:
        view.state, view.blocked_by = "BLOCKED", blocked_by
        return view
    mine = [e for e in events if e["stage"] == spec.name]
    started = any(e["kind"] == "stage_start" for e in mine)
    if finished and not started:
        view.state = NOT_IN_RUN
        view.steps = [{"name": n, "status": "not run", "detail": ""} for n in planned]
        return view
    view.will_read = list(spec.reads)
    view.will_write = [f"{spec.name}/{w}" for w in spec.writes] + list(spec.db_writes)
    if started:
        view.state = "RUNNING"
        undone = "not run" if finished else "pending"
        done = {e["step"]: e for e in mine if e["kind"] == "step" and e["step"] in planned}
        view.steps = [
            {
                "name": n,
                "status": EVENT_STATUS.get(done[n]["level"], "ok") if n in done else undone,
                "detail": done[n]["message"] if n in done else "",
            }
            for n in planned
        ]
        if finished:
            view.state, view.error = "FAILED", NO_MANIFEST
            view.will_read, view.will_write = [], []
    else:
        view.steps = [{"name": n, "status": "pending", "detail": ""} for n in planned]
    return view


def run_views(
    kind: str,
    manifests: Mapping[str, Mapping],
    events: Sequence[Mapping],
    *,
    run_id: str | None,
    numbers: Sequence[int] | None = None,
    blocked_by: str | None = None,
    finished: bool = False,
) -> list[StageView]:
    views = []
    for spec in stages_for(kind):
        if numbers is not None and spec.number not in numbers:
            continue
        view = build_view(
            spec, kind, manifests.get(spec.name), events, run_id=run_id, blocked_by=blocked_by, finished=finished
        )
        if view.state == "FAILED":
            blocked_by = spec.name
        views.append(view)
    return views


def project_views(training: Mapping, scoring: Mapping | None, project: Mapping | None) -> list[StageView]:
    """Run project = 9 panes: stages 0-5 of the training run, 6-8 of its scoring run. training and scoring are
    {"run_id", "manifests", "events", "finished"} ("finished" optional, default False: the run is still running);
    project is runs/<training>/project.json (None while training runs)."""
    views = run_views(
        "training",
        training["manifests"],
        training["events"],
        run_id=training["run_id"],
        finished=training.get("finished", False),
    )
    failed = next((v.name for v in views if v.state == "FAILED"), None)
    if failed is None and project is not None and project.get("blocked_by"):
        failed = project["blocked_by"]
    if scoring is not None:
        return views + run_views(
            "scoring",
            scoring["manifests"],
            scoring["events"],
            run_id=scoring["run_id"],
            finished=scoring.get("finished", False),
        )
    return views + run_views("scoring", {}, [], run_id=None, blocked_by=failed)


def pane_header(name: str, *parts: str) -> str:
    """A pane's first line, compact for a narrow pane: `stage6-batch_scoring · OK · 8.5 s`. The terminal keeps
    core.render.header_line, whose fixed-width dash ruler wraps badly in a three-column grid."""
    return " · ".join((name, *parts))


def pane_text(view: StageView) -> str:
    """The terminal pane: header, INPUT (with producers), STEPS, MEASURES, DECISIONS, WARNINGS, ERROR, OUTPUT
    (with run paths) and the next: handoff lines. A stage without a manifest shows its contract instead."""
    if view.state == "BLOCKED":
        return "\n".join(
            [pane_header(view.name, f"BLOCKED ({view.blocked_by} failed)"), "  did not start: nothing read or written"]
        )
    if view.state == NOT_IN_RUN:
        return "\n".join(
            [pane_header(view.name, "not in this run"), "  the run ended without starting it: nothing read or written"]
        )
    timing = () if view.duration_ms is None else (fmt_duration(view.duration_ms),)
    lines = [pane_header(view.name, view.state, *timing)]
    if view.inputs:
        lines += ["INPUT", *[f"  {line}" for line in view.inputs]]
    if view.will_read:
        lines += ["WILL READ", *[f"  {line}" for line in view.will_read]]
    lines += ["STEPS", *[f"  {s['status']:<9} {s['name']:<20} {s['detail']}" for s in view.steps]]
    if view.measures:
        lines += ["MEASURES", *[f"  {k:<28} {fmt_value(v)}" for k, v in view.measures]]
    if view.decisions:
        lines += ["DECISIONS", *[f"  {d}" for d in view.decisions]]
    if view.warnings:
        lines += ["WARNINGS", *[f"  ! {w}" for w in view.warnings]]
    if view.error:
        lines += ["ERROR", f"  {view.error}"]
    if view.outputs:
        lines += ["OUTPUT", *[f"  {line}" for line in view.outputs]]
    if view.will_write:
        lines += ["WILL WRITE", *[f"  {line}" for line in view.will_write]]
    lines += [f"next: {h}" for h in view.handoff]
    return "\n".join(lines)


def _producer_sha(manifests: Mapping[str, Mapping], path: str) -> str | None:
    stage, _, filename = path.partition("/")
    outputs = manifests.get(stage, {}).get("outputs", [])
    entry = next((o for o in outputs if o.get("kind") == "file" and o.get("path") == filename), None)
    return None if entry is None else entry.get("sha256")


def _reader_files(inputs: Sequence[Mapping], first: str) -> list[Mapping]:
    """The reader's file inputs a next[] read names: a folder (`stage4-training/ (all files)`), a run path, or
    a bare file name (`model_inputs_val.parquet`, the stages abbreviate after the first full path)."""
    files = [i for i in inputs if i.get("kind") == "file"]
    if first.endswith("/"):
        return [i for i in files if i.get("path", "").startswith(first)]
    if "/" in first:
        return [i for i in files if i.get("path") == first]
    return [i for i in files if i.get("path", "").rsplit("/", 1)[-1] == first]


def handoff_problems(manifests: Mapping[str, Mapping], registry_hashes: Mapping[str, str] | None = None) -> list[str]:
    """Acceptance check 5: every read in a stage's next[] appears in the reader's inputs, files with the same
    sha256 as their producer, tables by name; registry files match model_versions when hashes are given."""
    problems = []
    for manifest in manifests.values():
        for nxt in manifest.get("next", []):
            reader = manifests.get(nxt["stage"])
            if reader is None:
                continue
            inputs = reader.get("inputs", [])
            for read in nxt["reads"]:
                first = read.split()[0]
                if "/" not in first and "." not in first:
                    if not any(i.get("kind") == "db" and i.get("table") == first for i in inputs):
                        problems.append(f"{nxt['stage']}: table {first} is not among its inputs")
                    continue
                got = _reader_files(inputs, first)
                if not got:
                    problems.append(f"{nxt['stage']}: {read} is not among its inputs")
                    continue
                for entry in got:
                    path = entry["path"]
                    if path.startswith("models/registry/"):
                        want = (registry_hashes or {}).get(path.rsplit("/", 1)[-1])
                    else:
                        want = _producer_sha(manifests, path)
                    if want is not None and entry.get("sha256") != want:
                        problems.append(
                            f"{nxt['stage']}: {path} sha256 {entry.get('sha256', '')[:4]} differs from its "
                            f"producer ({want[:4]})"
                        )
    return problems


def path_problems(manifests: Mapping[str, Mapping], run_id: str) -> list[str]:
    """Acceptance check 4: run files are stage-relative; anything else lives under an allowed prefix or is a table."""
    problems = []
    for name, manifest in manifests.items():
        for entry in manifest.get("inputs", []):
            if entry.get("kind") == "db":
                if not TABLE.match(entry.get("table", "")):
                    problems.append(f"{name} input table {entry.get('table')}")
                continue
            path = entry["path"]
            if not (RUN_FILE.match(path) or path.startswith(f"runs/{run_id}/stage") or path.startswith(OUTSIDE)):
                problems.append(f"{name} input {path}")
        for entry in manifest.get("outputs", []):
            if entry.get("kind") != "file":
                continue
            path = entry["path"]
            if entry.get("role") in ("copy", "moved"):
                ok = path.startswith(OUTSIDE)
            else:
                ok = RUN_FILE.match(f"{name}/{path}") is not None
            if not ok:
                problems.append(f"{name} output {path}")
    return problems


def stage_of(name: str) -> StageSpec:
    return get_stage(name)
