"""Cohort performance on delayed labels (RESTRUCTURE_PLAN.md 6.5). Stage 7 computes AUC and Brier here and
stores them in monitor_results; the dashboard only reads them (conflict 16)."""

from __future__ import annotations

from collections.abc import Mapping

import numpy as np
from sklearn.metrics import brier_score_loss, roc_auc_score

from churnguard.stages.stage7_monitoring.bands import drop_band

COHORT_SQL = """SELECT p.batch_run_id::text, r.run_dir, p.churn_probability, p.threshold_used, o.churned,
       mv.cost_fn_eur, mv.cost_fp_eur, p.model_version_id
FROM customer_outcomes o
JOIN predictions p ON p.prediction_id = o.prediction_id
JOIN batch_runs r ON r.batch_run_id = p.batch_run_id
JOIN model_versions mv ON mv.model_version_id = p.model_version_id
WHERE p.batch_run_id IN (SELECT DISTINCT p2.batch_run_id FROM customer_outcomes o2
                         JOIN predictions p2 ON p2.prediction_id = o2.prediction_id
                         WHERE o2.labels_batch_run_id = %s)
ORDER BY p.batch_run_id, p.prediction_id"""


def cohort_metrics(y: np.ndarray, p: np.ndarray, threshold: float, cost_fn: float, cost_fp: float) -> dict:
    y = np.asarray(y, dtype=int)
    p = np.asarray(p, dtype=float)
    flagged = p >= threshold
    tp = int(np.sum(flagged & (y == 1)))
    fp = int(np.sum(flagged & (y == 0)))
    fn = int(np.sum(~flagged & (y == 1)))
    tn = int(np.sum(~flagged & (y == 0)))
    both = len(set(y.tolist())) == 2
    return {
        "n_labelled": len(y),
        "n_churned": int(y.sum()),
        "tp": tp,
        "fp": fp,
        "fn": fn,
        "tn": tn,
        "recall": tp / (tp + fn) if tp + fn else None,
        "precision": tp / (tp + fp) if tp + fp else None,
        "auc_roc": float(roc_auc_score(y, p)) if both else None,
        "brier": float(brier_score_loss(y, p)) if len(y) else None,
        "business_cost_eur": float(fn * cost_fn + fp * cost_fp),
    }


def grade(metrics: Mapping, reference: Mapping, perf: Mapping) -> dict[str, str]:
    return {name: drop_band(metrics[name], reference[name], metrics["n_churned"], perf) for name in perf["metrics"]}


def cohorts_for(conn, labels_batch_run_id: str) -> list[dict]:
    """Every cohort (scoring run) that received outcomes in this labels run, graded on all its outcomes."""
    rows = conn.execute(COHORT_SQL, (labels_batch_run_id,)).fetchall()
    out: dict[str, dict] = {}
    for run_id, run_dir, prob, threshold, churned, cost_fn, cost_fp, mv in rows:
        c = out.setdefault(
            run_id,
            {
                "cohort_batch_run_id": run_id,
                "cohort": run_dir,
                "model_version_id": mv,
                "threshold": threshold,
                "cost_fn": float(cost_fn),
                "cost_fp": float(cost_fp),
                "y": [],
                "p": [],
            },
        )
        c["y"].append(int(churned))
        c["p"].append(prob)
    return list(out.values())
