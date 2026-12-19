"""Terminal blocks, rendered from the stage contract, the live step lines
and the finished manifest. One header per stage, `..` step lines while it runs, then input / output / wrote /
next / status."""

from __future__ import annotations

import sys
import time
from typing import TextIO

from churnguard.core.stages import StageSpec

HEADER_WIDTH = 71
STATE_LABEL = {"ok": "OK", "warn": "WARN", "critical": "CRITICAL", "error": "FAILED"}


def fmt_int(n: int | float) -> str:
    return f"{int(n):,}"


def fmt_duration(ms: int | None) -> str:
    """One decimal of a second; under a tenth of a second "<0.1 s" (never "0.0 s")."""
    ms = ms or 0
    return "<0.1 s" if ms < 100 else f"{ms / 1000:.1f} s"


def fmt_shape(rows: int | None, columns: int | None) -> str:
    return "" if rows is None or columns is None else f"{fmt_int(rows)} x {fmt_int(columns)}"


def header_line(name: str, right: str) -> str:
    left = f"--- {name} "
    return left + "-" * max(3, HEADER_WIDTH - len(left)) + " " + right


def step_line(name: str, detail: str) -> str:
    return f"  .. {name:<24} {detail}"


def labelled(label: str, text: str) -> str:
    return f"  {label:<7} {text}"


def _file_text(entry: dict, prefix: str = "") -> str:
    path = f"{prefix}{entry['path']}"
    sha = entry.get("sha256")
    if not sha:
        return path
    return f"{path:<41} {fmt_shape(entry.get('rows'), entry.get('columns')):<12} sha256 {sha[:4]}..."


def _db_text(entry: dict) -> str:
    table = entry["table"]
    if entry.get("rows_written"):
        return f"{table} +{fmt_int(entry['rows_written'])}"
    if entry.get("verified_rows") is not None:
        return f"{table} verified ({fmt_int(entry['verified_rows'])} rows)"
    where = f" ({entry['filter']})" if entry.get("filter") else ""
    rows = f" {fmt_int(entry['rows'])} rows" if entry.get("rows") is not None else ""
    return f"{table}{where}{rows}"


def _wrote_text(entry: dict) -> str:
    if entry.get("role") == "report" and entry.get("rows") is not None:
        return f"{entry['path']} ({fmt_int(entry['rows'])} rows)"
    return entry["path"]


def summary_lines(manifest: dict) -> list[str]:
    lines: list[str] = []
    stage = manifest["stage"]
    for i, entry in enumerate(manifest.get("inputs", [])):
        text = _file_text(entry) if entry["kind"] == "file" else _db_text(entry)
        lines.append(labelled("input" if i == 0 else "", text))
    if manifest.get("error"):
        err = manifest["error"]
        lines.append(labelled("error", f"{err['type']}: {err['message']}"))
    outputs = manifest.get("outputs", [])
    own = [o for o in outputs if o["kind"] == "file" and o.get("role") not in ("copy", "moved")]
    for i, entry in enumerate(o for o in own if o.get("primary")):
        lines.append(labelled("output" if i == 0 else "", _file_text(entry, prefix=f"{stage}/")))
    wrote = [_wrote_text(o) for o in own if not o.get("primary")]
    wrote += [_db_text(o) for o in outputs if o["kind"] == "db"]
    wrote += [
        f"{o['path']} ({o['role']})" for o in outputs if o["kind"] == "file" and o.get("role") in ("copy", "moved")
    ]
    failed = manifest.get("status") == "failed"
    if wrote:
        lines.append(labelled("wrote", ("partial: " if failed else "") + ", ".join(wrote)))
    if not failed:
        for entry in manifest.get("next", []):
            lines.append(labelled("next", f"{entry['stage']} reads {', '.join(entry['reads'])}"))
    note = ""
    if manifest["level"] in ("warn", "critical") and manifest.get("warnings"):
        note = f"   {manifest['warnings'][0]}"
    lines.append(
        labelled("status", f"{STATE_LABEL[manifest['level']]}   {fmt_duration(manifest.get('duration_ms'))}{note}")
    )
    return lines


def run_header(label: str, run_kind: str, run_id: str, config_sha256: str, git_sha: str | None) -> list[str]:
    return [
        f"ChurnGuard {label}   {run_kind} {run_id}   config {config_sha256[:8]}   git {git_sha or 'unknown'}",
        f"run folder runs/{run_id}/",
    ]


def blocked_lines(names: list[str], failed_stage: str) -> list[str]:
    return [header_line(n, f"BLOCKED ({failed_stage} failed)" if i == 0 else "BLOCKED") for i, n in enumerate(names)]


def footer_failed(run_id: str, stage: str, command: str) -> str:
    return f"run {run_id} FAILED at {stage}, exit 1. Fix it, then: {command}"


def footer_done(run_id: str, worst_level: str, exit_code: int) -> str:
    return f"run {run_id} finished {STATE_LABEL[worst_level]}, exit {exit_code}"


class TerminalRenderer:
    def __init__(self, out: TextIO | None = None, pace_seconds: float = 0.0) -> None:
        self.out = out if out is not None else sys.stdout
        self.pace = pace_seconds

    def lines(self, lines: list[str]) -> None:
        for line in lines:
            print(line, file=self.out, flush=True)

    def stage_header(self, spec: StageSpec, run_kind: str, position: int, total: int) -> None:
        self.lines([header_line(spec.name, f"{run_kind} {position} of {total}")])

    def step(self, name: str, detail: str) -> None:
        self.lines([step_line(name, detail)])
        if self.pace:
            time.sleep(self.pace)

    def stage_summary(self, manifest: dict) -> None:
        self.lines(summary_lines(manifest))
