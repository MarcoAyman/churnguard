"""The production model and the registry, the share-HIGH trend (v_churn_trend) and the graded cohorts
(v_cohort_performance, completed scoring runs only, as core/results.py)."""

from __future__ import annotations

from churnguard.api import files
from churnguard.api.bodies import common
from churnguard.api.bodies.monitoring import REFERENCE_KEYS
from churnguard.api.reader import Reader, jsonable

SHAP_TOP = 10
GRADE_ORDER = ("none", "insufficient_data", "warning", "critical")  # monitor_status, mildest first


def reference_fields(reference: dict | None) -> dict:
    """ref_<key>: the scoring model's scoreable-test recall and precision and the counts they rest on (the keys the
    monitoring body's `reference` uses)."""
    reference = reference or {}
    return {f"ref_{k}": reference.get(k) for k in REFERENCE_KEYS}


def worst_grade(*grades: str | None) -> str | None:
    """A cohort's grade: the worse of its recall and precision grades (None when it was never graded)."""
    found = [g for g in grades if g is not None]
    return max(found, key=GRADE_ORDER.index) if found else None


def registry_sha(folder, name: str) -> str | None:
    """sha256 the registry manifest.json lists for one file (None when the manifest or the entry is missing)."""
    manifest = folder / "manifest.json"
    if not manifest.is_file():
        return None
    entry = files.read_json(manifest).get("files", {}).get(name)
    return entry.get("sha256") if isinstance(entry, dict) else entry


def model_body(reader: Reader) -> dict:
    production = common.production(reader)
    shap = None
    if production is not None:
        folder = reader.paths.base / str(production["artifact_dir"]).rstrip("/")
        path = folder / "shap_summary.json"
        if path.is_file() and registry_sha(folder, "shap_summary.json") == files.file_sha(path):
            data = files.read_json(path)
            top = sorted(data["top"], key=lambda r: (-r["mean_abs_shap"], r["feature"]))[:SHAP_TOP]
            shap = {"method": data.get("method"), "sample": data.get("sample"), "seed": data.get("seed"), "top": top}
    return {
        "production": production,
        "registry": reader.rows(
            "SELECT version, stage::text AS stage, registered_at, promoted_at, archived_at, model_sha256 "
            "FROM model_versions ORDER BY registered_at, model_version_id"
        ),
        "registry_events": reader.rows(
            "SELECT created_at, message FROM pipeline_events WHERE step = 'registry' ORDER BY event_id DESC"
        ),
        "shap": jsonable(shap),
    }


def trend_body(reader: Reader) -> dict:
    rows = reader.rows(
        "SELECT t.run_dir, t.as_of_date, t.completed_at, t.customers_scored, t.high_count, t.medium_count, "
        "t.low_count, t.onboarding_count, t.share_high, t.drift_alert, t.max_psi, t.max_psi_feature, "
        "t.alerts_raised, m.version AS model_version FROM v_churn_trend t "
        "JOIN batch_runs b ON b.batch_run_id = t.batch_run_id "
        "LEFT JOIN model_versions m ON m.model_version_id = b.model_version_id "
        "ORDER BY t.completed_at, t.batch_run_id"
    )
    return {"runs": [{"run_id": files.run_id_of(r.pop("run_dir")), **r} for r in rows]}


def cohorts_body(reader: Reader) -> dict:
    # Each cohort with the model that scored it, that model's scoreable-test reference, and the newest grade stage 7
    # stored for it in monitor_results (graded against that same reference).
    cohorts = reader.rows(
        "SELECT v.cohort_batch_run_id::text AS cohort_run_id, v.run_dir, v.as_of_date, m.version AS model_version, "
        'v.n_labelled, v.n_churned, v.tp, v.fp, v.fn, v.tn, v.recall, v."precision", v.business_cost_eur, '
        "m.metrics -> 'test_scoreable' AS reference, rg.status AS recall_status, pg.status AS precision_status "
        "FROM v_cohort_performance v JOIN batch_runs b ON b.batch_run_id = v.cohort_batch_run_id "
        "JOIN model_versions m ON m.model_version_id = v.model_version_id "
        "LEFT JOIN LATERAL (SELECT status::text AS status FROM monitor_results r WHERE r.monitor = 'performance' "
        "AND r.cohort_batch_run_id = v.cohort_batch_run_id AND r.metric = 'recall' ORDER BY r.result_id DESC "
        "LIMIT 1) rg ON true "
        "LEFT JOIN LATERAL (SELECT status::text AS status FROM monitor_results r WHERE r.monitor = 'performance' "
        "AND r.cohort_batch_run_id = v.cohort_batch_run_id AND r.metric = 'precision' ORDER BY r.result_id DESC "
        "LIMIT 1) pg ON true "
        "WHERE b.status = 'completed' ORDER BY v.as_of_date, v.cohort_batch_run_id"
    )
    for c in cohorts:
        c.update(reference_fields(c.pop("reference")))
        c["status"] = worst_grade(c["recall_status"], c["precision_status"])
    waiting = reader.rows(
        "SELECT as_of_date FROM batch_runs WHERE run_type = 'scoring' AND status = 'completed' "
        "AND batch_run_id NOT IN (SELECT cohort_batch_run_id FROM v_cohort_performance) "
        "ORDER BY as_of_date, batch_run_id"
    )
    latest = None
    labels = common.latest_completed(reader, "labels")
    if labels is not None:
        folder = reader.paths.base / labels["run_dir"]
        found = files.manifests(folder)
        s7 = found.get("stage7-monitoring", {})
        path = files.verified(folder, "stage7-monitoring", "cohort_performance.csv", s7)
        graded = files.read_csv(path) if path is not None else []
        if graded:
            last, metrics = graded[-1], s7.get("metrics", {})
            latest = {
                "run_id": files.run_id_of(labels["run_dir"]),
                "cohort_run_id": last["cohort_batch_run_id"],
                "auc_roc": last.get("auc_roc"),
                "brier": last.get("brier"),
                "outcomes_loaded": metrics.get("outcomes_loaded"),
                "linked": metrics.get("linked"),
                "unlinked": metrics.get("unlinked"),
                "deactivated": metrics.get("deactivated"),
            }
    return {
        "cohorts": [{**c, "run_id": files.run_id_of(c.pop("run_dir"))} for c in cohorts],
        "latest_labels": latest,
        "waiting": [w["as_of_date"] for w in waiting],
    }
