"""The Pipeline run page's model: one StageView per stage, built only from stage
manifests (finished stages), pipeline_events (the running stage) and the stage contract in core/stages.py (what a
stage that has not started will read and write). Pure; the console draws it from the API.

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
# Kept on one pane line: a shape (5,630 x 20) and a hash (sha256 5224...). NBSP joins them while lines are packed.
UNBROKEN = re.compile(r"\d[\d,]* x \d[\d,]*|sha256 \S+")
NBSP = "\u00a0"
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


_DICT_REPR = re.compile(r"\{('[^'{}]+': [^,{}]+(?:, '[^'{}]+': [^,{}]+)*)\}")
_DICT_ITEM = re.compile(r"'([^']+)': ([^,]+)")


def fmt_evidence(text: str) -> str:
    """A Python dict repr inside decision evidence ({'warning': 0.1, 'critical': 0.2}) as words: warning 0.1,
    critical 0.2. Old manifests keep the repr; the pane (terminal and console) prints the words."""
    return _DICT_REPR.sub(lambda m: ", ".join(f"{k} {v.strip()}" for k, v in _DICT_ITEM.findall(m.group(1))), text)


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
            f"{d['subject']}: {d['decision']}" + (f" ({fmt_evidence(str(d['evidence']))})" if d.get("evidence") else "")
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


def _slash_head(word: str, room: int) -> str:
    """The longest head of a path that ends at a slash and fits in room characters; empty when there is none."""
    cut = word.rfind("/", 0, max(room, 0))
    return word[: cut + 1] if cut >= 0 else ""


def wrap_line(text: str, width: int | None, indent: int = 0, *, hang: int = 2, lead: str = "") -> list[str]:
    """One pane line fitted to width characters (None: one line, as given). lead is kept verbatim (a padded
    column); the words of text are packed greedily, a continuation line is indented hang more. A word that fits
    on a fresh line is never split; a longer path breaks after a slash so the file name stays whole (falling back
    to the line's own indent when the name does not fit the hanging one); a word longer than a whole line is cut
    only as a last resort. Numbers are short words, so a number is never cut."""
    if width is None:
        return [" " * indent + " ".join(part for part in (lead, text) if part)]
    cont = indent + hang

    def start_for(word: str) -> int:
        for margin in (cont, indent):
            if len(word) <= width - margin or _slash_head(word, width - margin):
                return margin
        return cont

    text = UNBROKEN.sub(lambda m: m[0].replace(" ", NBSP), text)
    lines: list[str] = []
    line, used = " " * indent + lead, bool(lead)
    for word in text.split(" "):
        while word:
            room = width - len(line) - used
            if len(word) <= room:
                line, used = f"{line} {word}" if used else line + word, True
                break
            if used and len(word) <= width - start_for(word):
                lines.append(line)  # the whole word goes on the next line
                line, used = " " * start_for(word), False
                continue
            head = _slash_head(word, room) or ("" if used else word[: max(room, 1)])
            if head:
                line, word = (f"{line} {head}" if used else line + head), word[len(head) :]
            lines.append(line)
            line, used = " " * start_for(word), False
    if used or not lines:
        lines.append(line)
    return [line.replace(NBSP, " ") for line in lines]


def _header_lines(parts: Sequence[str], width: int | None) -> list[str]:
    """name · state · time on one line when it fits; otherwise the name keeps the first line and the rest goes on
    in lines that start with "· ", so the header is still read as one line once the wrapping is undone."""
    if width is None:
        return [pane_header(*parts)]
    lines = wrap_line(parts[0], width)
    for part in parts[1:]:
        if len(lines[-1]) + len(" · ") + len(part) <= width:
            lines[-1] += f" · {part}"
        else:
            lines += wrap_line(f"· {part}", width)
    return lines


def _measure_lines(measures: Sequence[tuple[str, object]], width: int | None) -> list[str]:
    """Labels padded to the longest label of the block, the value right after (5,630, not 5630). In a narrow pane
    the padding shrinks until every padded line fits; a label whose value cannot share its line even unpadded
    gets the value on the next line."""
    rows = [(k, fmt_value(v)) for k, v in measures]
    together = [(k, v) for k, v in rows if width is None or len(f"  {k} {v}") <= width]
    pad = max((len(k) for k, _ in together), default=0)
    while width is not None and pad and any(len(k) <= pad and 2 + pad + 1 + len(v) > width for k, v in together):
        pad -= 1
    lines = []
    for k, v in rows:
        if (k, v) in together:
            lines.append(f"  {k:<{pad}} {v}" if len(k) <= pad else f"  {k} {v}")
        else:
            lines += wrap_line(k, width, 2) + wrap_line(v, width, 4)
    return lines


def pane_text(view: StageView, width: int | None = None) -> str:
    """The terminal pane: header, INPUT (with producers), STEPS, MEASURES, DECISIONS, WARNINGS, ERROR, OUTPUT
    (with run paths) and the next: handoff lines. A stage without a manifest shows its contract instead. width is
    the pane's width in characters (the caller passes it): every line is fitted to it, so
    nothing is clipped at the pane's right edge; None leaves lines as they are."""

    def block(title: str, items: Sequence[str], prefix: str = "") -> list[str]:
        return [title, *[line for item in items for line in wrap_line(f"{prefix}{item}", width, 2)]] if items else []

    if view.state == "BLOCKED":
        head = _header_lines([view.name, f"BLOCKED ({view.blocked_by} failed)"], width)
        return "\n".join([*head, *wrap_line("did not start: nothing read or written", width, 2)])
    if view.state == NOT_IN_RUN:
        head = _header_lines([view.name, "not in this run"], width)
        return "\n".join([*head, *wrap_line("the run ended without starting it: nothing read or written", width, 2)])
    timing = () if view.duration_ms is None else (fmt_duration(view.duration_ms),)
    lines = _header_lines([view.name, view.state, *timing], width)
    lines += block("INPUT", view.inputs) + block("WILL READ", view.will_read)
    status_pad = max((len(s["status"]) for s in view.steps), default=0)
    lines += ["STEPS"]
    for s in view.steps:
        text = " ".join(part for part in (s["name"], s["detail"]) if part)
        lines += wrap_line(text, width, 2, lead=f"{s['status']:<{status_pad}}")
    if view.measures:
        lines += ["MEASURES", *_measure_lines(view.measures, width)]
    lines += block("DECISIONS", view.decisions) + block("WARNINGS", view.warnings, "! ")
    lines += block("ERROR", [view.error] if view.error else [])
    lines += block("OUTPUT", view.outputs) + block("WILL WRITE", view.will_write)
    lines += [line for h in view.handoff for line in wrap_line(f"next: {h}", width)]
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
