"""Stage 7 database writes: monitor_results, the batch_runs drift and outcome summary, customer_outcomes,
deactivation. One transaction per stage; the caller commits."""

from __future__ import annotations

from collections.abc import Iterable, Mapping

import pandas as pd
from psycopg.types.json import Jsonb

from churnguard.core.manifest import to_jsonable


def _num(value):
    return None if value is None or (isinstance(value, float) and value != value) else float(value)


def insert_monitor_rows(conn, batch_run_id: str, model_version_id: int | None, rows: Iterable[Mapping]) -> int:
    """A row's own model_version_id (a graded cohort's model) wins over the run-wide one."""
    params = [
        (
            batch_run_id,
            r.get("cohort_batch_run_id"),
            r.get("model_version_id", model_version_id),
            r["monitor"],
            r["subject"],
            r["metric"],
            _num(r.get("value")),
            _num(r.get("reference_value")),
            r.get("n_rows"),
            r["status"],
            Jsonb(to_jsonable(r.get("details", {}))),
        )
        for r in rows
    ]
    with conn.cursor() as cur:
        cur.executemany(
            "INSERT INTO monitor_results (batch_run_id, cohort_batch_run_id, model_version_id, monitor, subject, "
            "metric, value, reference_value, n_rows, status, details) VALUES (%s, %s, %s, %s::monitor_kind, %s, %s, "
            "%s, %s, %s, %s::monitor_status, %s)",
            params,
        )
    return len(params)


def close_drift(conn, batch_run_id: str, data: pd.DataFrame, alerts: int, drift_alert: bool) -> None:
    top = data.sort_values(["psi", "feature"], ascending=[False, True]).iloc[0]
    conn.execute(
        "UPDATE batch_runs SET max_psi = %s, max_psi_feature = %s, drift_alert = %s, alerts_raised = %s "
        "WHERE batch_run_id = %s",
        (float(top["psi"]), top["feature"], drift_alert, alerts, batch_run_id),
    )


def insert_outcomes(conn, labels_batch_run_id: str, windows: pd.DataFrame, source: str) -> tuple[int, int]:
    """(loaded, skipped): ON CONFLICT DO NOTHING turns an overlapping window (the EXCLUDE constraint) or a
    prediction that already has its outcome (the UNIQUE prediction_id) into a counted skip."""
    loaded = 0
    for w in windows.itertuples(index=False):
        prediction_id = None if w.prediction_id is None or pd.isna(w.prediction_id) else int(w.prediction_id)
        cur = conn.execute(
            "INSERT INTO customer_outcomes (customer_id, prediction_id, window_start, window_end, churned, "
            "churn_date, source, observed_at, labels_batch_run_id) VALUES (%s, %s, %s, %s, %s, %s, "
            "%s::outcome_source, now(), %s) ON CONFLICT DO NOTHING",
            (
                w.customer_id,
                prediction_id,
                w.window_start,
                w.window_end,
                bool(w.churned),
                w.churn_date,
                source,
                labels_batch_run_id,
            ),
        )
        loaded += cur.rowcount
    return loaded, len(windows) - loaded


def deactivate_churned(conn, labels_batch_run_id: str) -> int:
    cur = conn.execute(
        "UPDATE customers SET is_active = false, deactivated_at = now() WHERE is_active AND customer_id IN "
        "(SELECT customer_id FROM customer_outcomes WHERE labels_batch_run_id = %s AND churned)",
        (labels_batch_run_id,),
    )
    return cur.rowcount


def close_outcomes(
    conn, batch_run_id: str, *, received: int, quarantined: int, loaded: int, skipped: int, alerts: int
) -> None:
    conn.execute(
        "UPDATE batch_runs SET rows_received = %s, rows_quarantined = %s, rows_loaded = %s, outcomes_loaded = %s, "
        "outcomes_skipped = %s, alerts_raised = %s WHERE batch_run_id = %s",
        (received, quarantined, received - quarantined, loaded, skipped, alerts, batch_run_id),
    )
