"""Pipeline run bodies. Panes come from core.stage_view (the model the terminal prints); a finished stage also gets a
drawer: its manifest decisions and checks, the stage files that no longer match the run, and a preview of its
primary output (only when the file is verified). publishable() withholds previews that hold raw dataset rows."""

from __future__ import annotations

import copy
import dataclasses
from dataclasses import dataclass
from pathlib import Path

import pandas as pd

from churnguard.api import files
from churnguard.api.bodies import common
from churnguard.api.reader import Reader, jsonable
from churnguard.core.render import fmt_duration
from churnguard.core.stage_view import StageView, fmt_value, project_views, run_views

RECENT_RUNS = 50
PREVIEW_ROWS = 50
MISSING = "\u2014"
UNFINISHED = ("WAITING", "RUNNING", "BLOCKED", "NOT IN RUN")
# Stages whose parquet outputs hold rows of the raw dataset (CC BY-NC-SA): never published in the snapshot.
RAW_ROW_STAGES = ("stage0-ingest", "stage1-data_cleaning", "stage3-feature_engineering")
EVENTS_SQL = (
    "SELECT seq, stage, kind, step, level::text AS level, message, created_at FROM pipeline_events "
    "WHERE batch_run_id = %s ORDER BY seq, event_id"
)


def text(value: object) -> str:
    return MISSING if value is None else fmt_value(value)


def pane(view: StageView) -> dict:
    body = dataclasses.asdict(view)
    body["measures"] = [{"key": str(k), "text": text(v)} for k, v in view.measures]
    body["duration_text"] = None if view.duration_ms is None else fmt_duration(view.duration_ms)
    return jsonable(body)


def summary(reader: Reader, row: dict) -> dict:
    folder = reader.paths.base / row["run_dir"]
    project = files.json_or_none(folder / "project.json")
    request = files.json_or_none(folder / "request.json")
    is_project = row["run_type"] == "training" and (project is not None or (request or {}).get("kind") == "project")
    return {
        "run_id": files.run_id_of(row["run_dir"]),
        "batch_run_id": row["batch_run_id"],
        "run_type": row["run_type"],
        "status": row["status"],
        "started_at": row["started_at"],
        "completed_at": row["completed_at"],
        "as_of_date": row["as_of_date"],
        "failed_stage": row["failed_stage"],
        "failed_step": row["failed_step"],
        "is_project": is_project,
        "project": project,
        "request": request,
    }


def runs_body(reader: Reader) -> dict:
    """Newest first by run id: `<UTC start yyyymmdd-hhmmss>_<kind>_<hash>` is stamped from the run's own start, so
    the list reads in the order the console shows the ids."""
    rows = reader.rows(
        f"SELECT {common.RUN_COLUMNS} FROM batch_runs WHERE run_dir IS NOT NULL ORDER BY run_dir DESC LIMIT %s",
        (RECENT_RUNS,),
    )
    found = [summary(reader, r) for r in rows]
    running = next((r["run_id"] for r in found if r["status"] == "running"), None)
    latest_project = next((r["run_id"] for r in found if r["is_project"]), None)
    default = running or latest_project or (found[0]["run_id"] if found else None)
    return {"runs": found, "running": running, "latest_project": latest_project, "default": default}


def snapshot_runs(reader: Reader, ids: list[str]) -> dict:
    """runs.json of the snapshot: only the exported runs, the project's training run as default."""
    found = [summary(reader, common.run_row(reader, run_id)) for run_id in ids]
    return {"runs": found, "running": None, "latest_project": ids[0], "default": ids[0]}


@dataclass
class Ref:
    """One run: its batch_runs row, folder, manifests and pipeline_events (what project_views reads)."""

    row: dict
    folder: Path
    manifests: dict
    events: list[dict]

    @property
    def run_id(self) -> str:
        return files.run_id_of(self.row["run_dir"])

    @property
    def finished(self) -> bool:
        return self.row["status"] != "running"

    def for_views(self) -> dict:
        return {"run_id": self.run_id, "manifests": self.manifests, "events": self.events, "finished": self.finished}


def ref_of(reader: Reader, row: dict) -> Ref:
    folder = reader.paths.base / row["run_dir"]
    return Ref(row, folder, files.manifests(folder), reader.rows(EVENTS_SQL, (row["batch_run_id"],)))


@dataclass
class Loaded:
    summary: dict
    kind: str  # project | training | scoring | labels
    status: str
    views: list[StageView]
    labels: list[StageView] | None
    refs: list[Ref]
    linked: dict


def _project_status(project: dict | None, row_status: str) -> str:
    """A Run project runs until project.json says it ended (the training row completes before scoring starts)."""
    if row_status == "running" or project is None:
        return row_status
    return {"running": "running", "completed": "completed"}.get(project.get("status"), "failed")


def load(reader: Reader, run_id: str) -> Loaded | None:
    row = common.run_row(reader, run_id)
    if row is None:
        return None
    head = summary(reader, row)
    ref = ref_of(reader, row)
    if not head["is_project"]:
        views = run_views(row["run_type"], ref.manifests, ref.events, run_id=ref.run_id, finished=ref.finished)
        linked = {k: (ref.run_id if k == row["run_type"] else None) for k in ("training", "scoring", "labels")}
        return Loaded(head, row["run_type"], row["status"], views, None, [ref], linked)
    project = head["project"]
    scoring = None
    if project and project.get("scoring"):
        found = common.run_row(reader, project["scoring"])
        scoring = None if found is None else ref_of(reader, found)
    elif project and project.get("status") == "running":
        found = reader.one(
            f"SELECT {common.RUN_COLUMNS} FROM batch_runs WHERE run_type = 'scoring' AND status = 'running' "
            "AND run_dir IS NOT NULL ORDER BY started_at DESC, batch_run_id LIMIT 1"
        )
        scoring = None if found is None else ref_of(reader, found)
    views = project_views(ref.for_views(), None if scoring is None else scoring.for_views(), project)
    labels_ref = None
    if project and project.get("labels"):
        found = common.run_row(reader, project["labels"])
        labels_ref = None if found is None else ref_of(reader, found)
    labels = None
    if labels_ref is not None:
        labels = run_views(
            "labels", labels_ref.manifests, labels_ref.events, run_id=labels_ref.run_id, finished=labels_ref.finished
        )
    linked = {
        "training": ref.run_id,
        "scoring": None if scoring is None else scoring.run_id,
        "labels": None if labels_ref is None else labels_ref.run_id,
    }
    refs = [r for r in (ref, scoring, labels_ref) if r is not None]
    return Loaded(head, "project", _project_status(project, row["status"]), views, labels, refs, linked)


def preview(folder: Path, stage: str, manifest: dict) -> dict | None:
    """The primary output, verified: a table (first PREVIEW_ROWS rows), JSON, markdown or a binary note; changed or
    missing when the file does not match the run."""
    primary = next((o for o in manifest.get("outputs", []) if o.get("kind") == "file" and o.get("primary")), None)
    if primary is None:
        return None
    name = primary["path"]
    rel = f"{stage}/{name}"
    state = files.file_state(folder, stage, name, manifest)
    if state != "ok":
        return {"path": rel, "kind": state}
    path = folder / stage / name
    if path.suffix in (".csv", ".parquet"):
        frame = pd.read_csv(path) if path.suffix == ".csv" else pd.read_parquet(path)
        head = frame.head(PREVIEW_ROWS)
        return {
            "path": rel,
            "kind": "table",
            "columns": [str(c) for c in frame.columns],
            "rows": jsonable(head.to_numpy(dtype=object).tolist()),
            "total_rows": len(frame),
        }
    if path.suffix == ".json":
        return {"path": rel, "kind": "json", "json": files.read_json(path)}
    if path.suffix == ".md":
        return {"path": rel, "kind": "markdown", "text": path.read_text(encoding=files.ENCODING)}
    return {"path": rel, "kind": "binary", "bytes": path.stat().st_size}


def _drift(folder: Path, manifest: dict) -> dict | None:
    path = files.verified(folder, "stage7-monitoring", "data_drift.csv", manifest)
    if path is None:
        return None
    rows = sorted(files.read_csv(path), key=lambda r: (-(r["psi"] or 0.0), r["feature"]))
    bands = next((d.get("evidence") for d in manifest.get("decisions", []) if d.get("subject") == "bands"), None)
    keep = ("feature", "kind", "psi", "status", "n_rows")
    return {"rows": [{k: r[k] for k in keep} for r in rows], "bands": bands}


def drawer(ref: Ref, view: StageView) -> dict:
    manifest = ref.manifests.get(view.name, {})
    checks = [
        {
            "name": c.get("name"),
            "status": c.get("status"),
            "value": text(c.get("value")),
            "expected": text(c.get("expected")),
        }
        for c in manifest.get("checks", [])
    ]
    return {
        "run_id": ref.run_id,
        "stage": view.name,
        "decisions": jsonable(manifest.get("decisions", [])),
        "checks": checks,
        "changed": files.changed_files(ref.folder, view.name, manifest),
        "preview": preview(ref.folder, view.name, manifest),
        "drift": _drift(ref.folder, manifest) if view.name == "stage7-monitoring" else None,
    }


def run_detail(reader: Reader, run_id: str) -> dict | None:
    loaded = load(reader, run_id)
    if loaded is None:
        return None
    by_run = {r.run_id: r for r in loaded.refs}
    drawers = {}
    for view in [*loaded.views, *(loaded.labels or [])]:
        if view.state not in UNFINISHED and view.run_id in by_run:
            drawers[f"{view.run_id}/{view.name}"] = drawer(by_run[view.run_id], view)
    failed = next((r.row for r in loaded.refs if r.row["status"] == "failed"), None)
    return {
        "run": loaded.summary,
        "kind": loaded.kind,
        "status": loaded.status,
        "failed": None
        if failed is None
        else {"stage": failed["failed_stage"], "step": failed["failed_step"], "message": failed["error_message"]},
        "linked": loaded.linked,
        "stages": [pane(v) for v in loaded.views],
        "labels": None if loaded.labels is None else [pane(v) for v in loaded.labels],
        "drawers": drawers,
    }


def _raw_rows(stage: str, path: str) -> bool:
    return stage in RAW_ROW_STAGES and path.endswith(".parquet")


def publishable(detail: dict) -> dict:
    """The run detail as the snapshot may publish it: previews of raw dataset rows keep their shape, not the rows."""
    out = copy.deepcopy(detail)
    for item in out["drawers"].values():
        shown = item.get("preview")
        if shown and shown["kind"] == "table" and _raw_rows(item["stage"], shown["path"]):
            item["preview"] = {
                "path": shown["path"],
                "kind": "withheld",
                "columns": shown["columns"],
                "total_rows": shown["total_rows"],
            }
    return out
