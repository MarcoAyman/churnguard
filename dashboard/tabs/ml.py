"""ML engineer tab (RESTRUCTURE_PLAN.md 7.3; rollback history is cut)."""

from __future__ import annotations

import streamlit as st

from dashboard import layout
from dashboard.components import last_training


def render(db) -> None:
    st.subheader("Last training")
    last_training.render(db)

    st.subheader("Run heartbeat")
    runs = db.frame(
        "SELECT run_dir, run_type::text, status::text, rows_received, rows_quarantined, customers_scored, "
        "onboarding_count, cooldown_skipped, duration_seconds, started_at FROM batch_runs "
        "ORDER BY started_at DESC LIMIT %s",
        (layout.HEARTBEAT_RUNS,),
    )
    st.dataframe(runs, width="stretch", hide_index=True)

    st.subheader("Data drift")
    drift = db.frame(
        "SELECT r.run_dir, m.subject, m.value AS psi, m.status::text FROM monitor_results m "
        "JOIN batch_runs r USING (batch_run_id) WHERE m.monitor = 'data_drift' ORDER BY r.started_at"
    )
    if drift.empty:
        st.info("No monitoring results yet.")
    else:
        drift["psi"] = drift["psi"].astype(float)
        st.dataframe(drift.pivot_table(index="subject", columns="run_dir", values="psi"), width="stretch")

    st.subheader("Schema and prediction drift")
    st.dataframe(
        db.frame(
            "SELECT r.run_dir, m.monitor::text, m.subject, m.metric, m.value, m.reference_value, m.status::text "
            "FROM monitor_results m JOIN batch_runs r USING (batch_run_id) "
            "WHERE m.monitor IN ('schema_drift', 'prediction_drift') AND m.status <> 'none' "
            "ORDER BY r.started_at DESC"
        ),
        width="stretch",
        hide_index=True,
    )

    st.subheader("Performance on delayed labels")
    perf = db.frame(
        'SELECT run_dir, n_labelled, n_churned, recall, "precision", business_cost_eur '
        "FROM v_cohort_performance ORDER BY as_of_date"
    )
    if perf.empty:
        st.info("Waiting for labels: a cohort is graded once its outcome window has closed.")
    else:
        st.dataframe(perf, width="stretch", hide_index=True)

    st.subheader("Registry")
    st.dataframe(
        db.frame(
            "SELECT version, stage::text, registered_at, promoted_at, archived_at, model_sha256 "
            "FROM model_versions ORDER BY registered_at"
        ),
        width="stretch",
        hide_index=True,
    )
    st.dataframe(
        db.frame("SELECT created_at, message FROM pipeline_events WHERE step = 'registry' ORDER BY event_id DESC"),
        width="stretch",
        hide_index=True,
    )

    st.subheader("Quarantine")
    st.dataframe(
        db.frame(
            "SELECT batch_run_id::text, row_number, customer_id, failed_checks FROM quarantine_rows "
            "ORDER BY quarantine_id DESC LIMIT %s",
            (layout.ROW_LIMIT,),
        ),
        width="stretch",
    )

    st.subheader("Lineage")
    pid = st.text_input("Prediction id", key="lineage_id")
    if pid.strip().isdigit():
        st.json(db.one("SELECT * FROM v_prediction_lineage WHERE prediction_id = %s", (int(pid),)) or {})
