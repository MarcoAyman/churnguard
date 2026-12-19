"""make export (spec section 7): web/public/data/ holds exactly the API bodies of the newest completed Run project,
so the console works with no backend. Run details pass through runs.publishable (raw dataset rows withheld);
Database rows are never exported. No clock is read, so exporting twice gives identical bytes. Bodies are built
first and written to a temporary folder that replaces the old one, so a refusal or an error writes nothing."""

from __future__ import annotations

import json
import shutil
from datetime import datetime
from pathlib import Path

from churnguard.api.bodies import common, database, model, monitoring, overview, replay, risk, runs, training
from churnguard.api.reader import Reader

FORMAT = "churnguard.console-snapshot/1"
LINEAGE_TOP = 20  # lineage files for the first rows of the call list


class NothingToExport(RuntimeError):
    pass


def _write(path: Path, body: object) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(body, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")


def snapshot_bodies(reader: Reader) -> dict[str, object]:
    """Relative path -> body: everything the snapshot holds."""
    project = common.latest_project(reader)
    if project is None:
        raise NothingToExport("no completed Run project: run `make project` first")
    production = common.production(reader)
    if production is None:
        raise NothingToExport("no production model: run `make promote VERSION=<version>`")
    ids = project.ids
    calls = risk.risk_body(reader)
    out: dict[str, object] = {
        "overview.json": overview.overview_body(reader),
        "runs.json": runs.snapshot_runs(reader, ids),
        "training.json": training.training_body(reader),
        "eda.json": training.eda_body(reader),
        "model.json": model.model_body(reader),
        "risk.json": calls,
        "trend.json": model.trend_body(reader),
        "monitoring.json": monitoring.monitoring_body(reader),
        "cohorts.json": model.cohorts_body(reader),
        "db/schema.json": database.schema_body(reader),
    }
    for run_id in ids:
        out[f"runs/{run_id}.json"] = runs.publishable(runs.run_detail(reader, run_id))
    out[f"replay/{ids[0]}.json"] = replay.replay_body(reader, ids[0])
    lineage_ids: list[int] = []
    if calls is not None:
        top = [r["customer_id"] for r in calls["call_list"][:LINEAGE_TOP]]
        batch = common.run_row(reader, calls["run_id"])["batch_run_id"]
        found = reader.rows(
            "SELECT prediction_id FROM predictions WHERE batch_run_id = %s AND customer_id = ANY(%s) "
            "ORDER BY prediction_id",
            (batch, top),
        )
        for row in found:
            out[f"lineage/{row['prediction_id']}.json"] = database.lineage_body(reader, row["prediction_id"])
            lineage_ids.append(row["prediction_id"])
    out["meta.json"] = {
        "format": FORMAT,
        "snapshot_of": max((r["completed_at"] for r in project.rows), key=datetime.fromisoformat),
        "code_version": project.training["code_version"],
        "model_version": production["version"],
        "project_run_id": ids[0],
        "runs": ids,
        "lineage_ids": lineage_ids,
    }
    return out


def write_export(reader: Reader, out: Path) -> Path:
    bodies = snapshot_bodies(reader)  # raises NothingToExport before anything is written
    tmp = out.with_name(f"{out.name}.tmp")
    shutil.rmtree(tmp, ignore_errors=True)
    for rel, body in bodies.items():
        _write(tmp / rel, body)
    shutil.rmtree(out, ignore_errors=True)
    tmp.rename(out)
    return out
