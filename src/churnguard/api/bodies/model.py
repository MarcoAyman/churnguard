"""The production model and the registry, the share-HIGH trend (v_churn_trend) and the graded cohorts
(v_cohort_performance, completed scoring runs only, as core/results.py)."""

from __future__ import annotations

from churnguard.api import files
from churnguard.api.bodies import common
from churnguard.api.reader import Reader, jsonable

SHAP_TOP = 10


def model_body(reader: Reader) -> dict:
    production = common.production(reader)
    shap = None
    if production is not None:
        path = reader.paths.base / production["artifact_dir"] / "shap_summary.json"
        if path.is_file():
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
        "SELECT run_dir, as_of_date, completed_at, customers_scored, high_count, medium_count, low_count, "
        "onboarding_count, share_high, drift_alert, max_psi, max_psi_feature, alerts_raised "
        "FROM v_churn_trend ORDER BY completed_at, batch_run_id"
    )
    return {"runs": [{"run_id": files.run_id_of(r.pop("run_dir")), **r} for r in rows]}


def cohorts_body(reader: Reader) -> dict:
    cohorts = reader.rows(
        "SELECT v.cohort_batch_run_id::text AS cohort_run_id, v.run_dir, v.as_of_date, v.n_labelled, v.n_churned, "
        'v.tp, v.fp, v.fn, v.tn, v.recall, v."precision", v.business_cost_eur FROM v_cohort_performance v '
        "JOIN batch_runs b ON b.batch_run_id = v.cohort_batch_run_id WHERE b.status = 'completed' "
        "ORDER BY v.as_of_date, v.cohort_batch_run_id"
    )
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
