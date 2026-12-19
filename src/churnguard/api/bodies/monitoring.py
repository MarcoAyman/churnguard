"""Monitoring: the newest completed scoring run's stage 7 files (data drift, schema drift, alerts) and manifest
metrics (prediction drift), its quarantined rows, the bands from config/pipeline.yaml, the scoreable-test
reference of the production model, and the run heartbeat (last 30 runs with their highest stage level)."""

from __future__ import annotations

from churnguard.api import files
from churnguard.api.bodies import common
from churnguard.api.reader import Reader, jsonable
from churnguard.core import results as core_results
from churnguard.core.manifest import LEVELS

HEARTBEAT_RUNS = 30
QUARANTINE_ROWS = 50
S7 = "stage7-monitoring"
REFERENCE_KEYS = ("recall", "precision", "n_samples", "n_churned", "flagged", "true_positives")
PREDICTION_KEYS = ("score_psi", "score_psi_status", "flagged_share", "flagged_share_reference", "mean_probability")


def _highest_level(reader: Reader, row: dict) -> str | None:
    if row["status"] == "failed":
        return "error"
    if row["status"] == "running":
        return None
    levels = [m.get("level") for m in files.manifests(reader.paths.base / row["run_dir"]).values()]
    levels = [lv for lv in levels if lv in LEVELS]
    return max(levels, key=LEVELS.index) if levels else None


def heartbeat(reader: Reader) -> dict:
    counts = reader.one(
        "SELECT count(*) FILTER (WHERE status = 'completed') AS completed, "
        "count(*) FILTER (WHERE status = 'failed') AS failed, max(completed_at) AS last_finished FROM batch_runs"
    )
    rows = reader.rows(
        f"SELECT {common.RUN_COLUMNS} FROM batch_runs WHERE run_dir IS NOT NULL "
        "ORDER BY started_at DESC, batch_run_id LIMIT %s",
        (HEARTBEAT_RUNS,),
    )
    versions = {
        r["model_version_id"]: r["version"]
        for r in reader.rows("SELECT model_version_id, version FROM model_versions ORDER BY model_version_id")
    }
    keep = (
        "run_type",
        "status",
        "started_at",
        "rows_received",
        "rows_quarantined",
        "customers_scored",
        "onboarding_count",
        "cooldown_skipped",
        "outcomes_loaded",
        "alerts_raised",
        "duration_seconds",
    )
    runs = [
        {
            "run_id": files.run_id_of(r["run_dir"]),
            **{k: r[k] for k in keep},
            "model_version": versions.get(r["model_version_id"]),
            "level": _highest_level(reader, r),
        }
        for r in rows
    ]
    return {**counts, "runs": runs}


def monitoring_body(reader: Reader) -> dict | None:
    row = common.latest_completed(reader, "scoring")
    if row is None:
        return None
    folder = reader.paths.base / row["run_dir"]
    found = files.manifests(folder)
    s7 = found.get(S7, {})

    def rows(name):
        path = files.verified(folder, S7, name, s7)
        return files.read_csv(path) if path else []

    alerts_path = files.verified(folder, S7, "alerts.json", s7)
    drift = sorted(rows("data_drift.csv"), key=lambda r: (-(r["psi"] or 0.0), r["feature"]))
    config = common.pipeline_section(reader, S7)
    production = common.production(reader)
    scoreable = (production or {}).get("metrics", {}).get("test_scoreable", {})
    quarantined = reader.rows(
        "SELECT row_number, customer_id, failed_checks FROM quarantine_rows WHERE batch_run_id = %s "
        "ORDER BY row_number, quarantine_id LIMIT %s",
        (row["batch_run_id"], QUARANTINE_ROWS),
    )
    return {
        "run_id": files.run_id_of(row["run_dir"]),
        "as_of_date": row["as_of_date"],
        "level": s7.get("level"),
        "exit_code": found.get("stage8-reporting", {}).get("metrics", {}).get("exit_code"),
        "alerts": [] if alerts_path is None else jsonable(files.read_json(alerts_path)),
        "bands": {
            "psi": config["psi"],
            "quarantine_rate": config["quarantine_rate"],
            "performance": {k: config["performance"][k] for k in ("warning_drop", "critical_drop", "min_churners")},
        },
        "drift": [{k: r[k] for k in ("feature", "kind", "psi", "status", "n_rows")} for r in drift],
        "prediction": {k: s7.get("metrics", {}).get(k) for k in PREDICTION_KEYS},
        "schema": rows("schema_drift.csv"),
        "quarantine": {
            "rows_received": row["rows_received"],
            "rows_quarantined": row["rows_quarantined"],
            "rows": quarantined,
        },
        # the production model's scoreable-test metrics and the counts they rest on
        "reference": None if not scoreable else {k: scoreable.get(k) for k in REFERENCE_KEYS},
        "heartbeat": heartbeat(reader),
        "steady_note": core_results.STEADY_NOTE,
    }
