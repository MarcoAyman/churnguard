"""Run list and run detail: panes equal core.stage_view, drawers exist for finished stages, previews follow the
sha256 rule, publishable() withholds raw dataset rows."""

import json
from datetime import datetime

import pytest

from churnguard.api import files
from churnguard.api.bodies import runs
from churnguard.core.hashing import sha256_file
from churnguard.core.stage_view import StageView, project_views


def test_pane_formats_measures_and_duration_like_the_terminal():
    view = StageView(
        "stage4-training",
        4,
        "OK",
        "r1",
        measures=[("n_trees", 222), ("threshold", 0.38017091), ("x", None)],
        duration_ms=2050,
    )
    body = runs.pane(view)
    assert body["measures"] == [
        {"key": "n_trees", "text": "222"},
        {"key": "threshold", "text": "0.3802"},
        {"key": "x", "text": "\u2014"},
    ]
    assert body["duration_text"] == "2.0 s" and body["state"] == "OK" and body["will_read"] == []


def _manifest(folder, stage, name, text, primary=True):
    (folder / stage).mkdir(parents=True, exist_ok=True)
    (folder / stage / name).write_text(text)
    entry = {
        "kind": "file",
        "path": name,
        "sha256": sha256_file(folder / stage / name),
        "role": "report",
        "primary": primary,
    }
    return {"stage": stage, "outputs": [entry]}


def test_preview_kinds(tmp_path):
    m = _manifest(tmp_path, "stage8-reporting", "run_report.md", "# Run report\n")
    assert runs.preview(tmp_path, "stage8-reporting", m) == {
        "path": "stage8-reporting/run_report.md",
        "kind": "markdown",
        "text": "# Run report\n",
    }
    m = _manifest(tmp_path, "stage7-monitoring", "data_drift.csv", "feature,psi\na,0.5\nb,\n")
    assert runs.preview(tmp_path, "stage7-monitoring", m) == {
        "path": "stage7-monitoring/data_drift.csv",
        "kind": "table",
        "columns": ["feature", "psi"],
        "rows": [["a", 0.5], ["b", None]],
        "total_rows": 2,
    }
    (tmp_path / "stage7-monitoring" / "data_drift.csv").write_text("edited")
    assert runs.preview(tmp_path, "stage7-monitoring", m) == {
        "path": "stage7-monitoring/data_drift.csv",
        "kind": "changed",
    }
    assert runs.preview(tmp_path, "stage5-evaluation_registry", {"outputs": []}) is None


def test_publishable_withholds_raw_dataset_rows_only():
    table = {"kind": "table", "columns": ["a"], "rows": [[1]], "total_rows": 5630}
    detail = {
        "drawers": {
            "r/stage0-ingest": {"stage": "stage0-ingest", "preview": {"path": "stage0-ingest/raw.parquet", **table}},
            "r/stage6-batch_scoring": {
                "stage": "stage6-batch_scoring",
                "preview": {"path": "stage6-batch_scoring/predictions.csv", **table},
            },
        }
    }
    out = runs.publishable(detail)
    assert out["drawers"]["r/stage0-ingest"]["preview"] == {
        "path": "stage0-ingest/raw.parquet",
        "kind": "withheld",
        "columns": ["a"],
        "total_rows": 5630,
    }
    assert out["drawers"]["r/stage6-batch_scoring"]["preview"]["rows"] == [[1]]
    assert detail["drawers"]["r/stage0-ingest"]["preview"]["kind"] == "table"  # input untouched


@pytest.mark.db
@pytest.mark.data
def test_runs_body_lists_runs_newest_first_with_project_links(console_reader, project_ids):
    body = runs.runs_body(console_reader)
    ids = [r["run_id"] for r in body["runs"]]
    started = [datetime.fromisoformat(r["started_at"]) for r in body["runs"]]
    assert started == sorted(started, reverse=True)  # newest first by start, the whole list
    # the shared test DB also holds rows other tests made (e.g. a run_dir with an invented date): the run ids of this
    # fixture's own runs are stamped from their starts, so they read newest first too
    own = {project_ids.training, project_ids.scoring, project_ids.failed_training} | (
        {project_ids.labels} if project_ids.labels else set()
    )
    listed = [i for i in ids if i in own]
    assert listed == sorted(own, reverse=True)
    assert project_ids.training in ids and project_ids.scoring in ids
    mine = next(r for r in body["runs"] if r["run_id"] == project_ids.training)
    assert mine["is_project"] and mine["project"]["scoring"] == project_ids.scoring
    assert body["running"] is None and body["latest_project"] in (project_ids.training, project_ids.failed_training)
    assert body["default"] == body["latest_project"]


@pytest.mark.db
@pytest.mark.data
def test_project_detail_has_nine_panes_equal_to_stage_view(console_reader, project_ids, project_runs):
    detail = runs.run_detail(console_reader, project_ids.training)
    assert detail["kind"] == "project" and detail["status"] == "completed" and detail["failed"] is None
    assert [p["number"] for p in detail["stages"]] == list(range(9))
    assert detail["linked"] == {
        "training": project_ids.training,
        "scoring": project_ids.scoring,
        "labels": project_ids.labels,
    }
    base = project_runs.paths.base
    train_m = files.manifests(base / "runs" / project_ids.training)
    score_m = files.manifests(base / "runs" / project_ids.scoring)
    events = console_reader.rows(runs.EVENTS_SQL, (project_runs.done.training.batch_run_id,))
    sevents = console_reader.rows(runs.EVENTS_SQL, (project_runs.done.scoring.batch_run_id,))
    want = project_views(
        {"run_id": project_ids.training, "manifests": train_m, "events": events, "finished": True},
        {"run_id": project_ids.scoring, "manifests": score_m, "events": sevents, "finished": True},
        json.loads((base / "runs" / project_ids.training / "project.json").read_text()),
    )
    assert detail["stages"] == [runs.pane(v) for v in want]
    finished = [p for p in detail["stages"] if p["state"] not in runs.UNFINISHED]
    assert sorted(detail["drawers"]) == sorted(f"{p['run_id']}/{p['name']}" for p in finished)
    drift = detail["drawers"][f"{project_ids.scoring}/stage7-monitoring"]["drift"]
    psi = {
        r["feature"]: r["psi"]
        for r in files.read_csv(base / "runs" / project_ids.scoring / "stage7-monitoring" / "data_drift.csv")
    }
    assert {r["feature"]: r["psi"] for r in drift["rows"]} == psi
    assert [r["psi"] for r in drift["rows"]] == sorted(psi.values(), reverse=True)


@pytest.mark.db
@pytest.mark.data
def test_failed_project_blocks_the_scoring_panes(console_reader, project_ids):
    detail = runs.run_detail(console_reader, project_ids.failed_training)
    states = {p["name"]: p["state"] for p in detail["stages"]}
    assert states["stage5-evaluation_registry"] == "FAILED"
    assert {states[f] for f in ("stage6-batch_scoring", "stage7-monitoring", "stage8-reporting")} == {"BLOCKED"}
    assert detail["status"] == "failed" and detail["failed"]["stage"] == "stage5-evaluation_registry"


@pytest.mark.db
@pytest.mark.data
def test_unknown_run_is_none(console_reader):
    assert runs.run_detail(console_reader, "20990101-000000_training_00000000") is None
