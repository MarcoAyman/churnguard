"""ML engineer tab (RESTRUCTURE_PLAN.md 7.3; rollback history is cut)."""

from __future__ import annotations

import streamlit as st

from churnguard.core.config import load_pipeline_config
from dashboard import layout, logic
from dashboard.components import last_training

STEADY_NOTE = (
    "Steady keeps behaviour and acquisition constant, but the simulated base is a closed cohort that gains a month "
    "of tenure per drop, so tenure PSI rises until the critical drift alert fires; score drift and graded "
    "performance stay in band."
)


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
    st.dataframe(logic.table(runs), width="stretch", hide_index=True)

    st.subheader("Data drift")
    drift = db.frame(
        "SELECT r.run_dir, m.subject, m.value AS psi, m.status::text FROM monitor_results m "
        "JOIN batch_runs r USING (batch_run_id) WHERE m.monitor = 'data_drift' ORDER BY r.started_at"
    )
    if drift.empty:
        st.info("No monitoring results yet.")
    else:
        st.dataframe(logic.table(logic.drift_table(drift)), width="stretch")
        psi = load_pipeline_config().section("stage7-monitoring")["psi"]
        warning, critical = psi["warning"], psi["critical"]
        st.caption(
            f"PSI per feature and run; status is the latest run's. Bands from config/pipeline.yaml: none below "
            f"{warning:g}, warning {warning:g} to {critical:g}, critical above {critical:g}."
        )
        st.caption(STEADY_NOTE)

    st.subheader("Schema and prediction drift")
    st.dataframe(
        logic.table(
            db.frame(
                "SELECT r.run_dir, m.monitor::text, m.subject, m.metric, m.value, m.reference_value, m.status::text "
                "FROM monitor_results m JOIN batch_runs r USING (batch_run_id) "
                "WHERE m.monitor IN ('schema_drift', 'prediction_drift') AND m.status <> 'none' "
                "ORDER BY r.started_at DESC"
            )
        ),
        width="stretch",
        hide_index=True,
    )

    st.subheader("Performance on delayed labels")
    # Only cohorts of completed scoring runs (as core/results.py): a reaped or failed run may have written
    # predictions before it stopped, but it never produced its call list.
    perf = db.frame(
        'SELECT v.run_dir, v.n_labelled, v.n_churned, v.recall, v."precision", v.business_cost_eur '
        "FROM v_cohort_performance v JOIN batch_runs b ON b.batch_run_id = v.cohort_batch_run_id "
        "WHERE b.status = 'completed' ORDER BY v.as_of_date"
    )
    if perf.empty:
        st.info("Waiting for labels: a cohort is graded once its outcome window has closed.")
    else:
        st.dataframe(logic.table(perf), width="stretch", hide_index=True)
        st.caption("Cohorts of completed scoring runs only.")

    st.subheader("Registry")
    st.dataframe(
        logic.table(
            db.frame(
                "SELECT version, stage::text, registered_at, promoted_at, archived_at, model_sha256 "
                "FROM model_versions ORDER BY registered_at"
            )
        ),
        width="stretch",
        hide_index=True,
    )
    st.dataframe(
        logic.table(
            db.frame("SELECT created_at, message FROM pipeline_events WHERE step = 'registry' ORDER BY event_id DESC")
        ),
        width="stretch",
        hide_index=True,
    )

    st.subheader("Quarantine")
    st.dataframe(
        logic.table(
            db.frame(
                "SELECT batch_run_id::text, row_number, customer_id, failed_checks FROM quarantine_rows "
                "ORDER BY quarantine_id DESC LIMIT %s",
                (layout.ROW_LIMIT,),
            )
        ),
        width="stretch",
    )

    st.subheader("Lineage")
    pid = st.text_input("Prediction id", key="lineage_id")
    if pid.strip().isdigit():
        st.json(db.one("SELECT * FROM v_prediction_lineage WHERE prediction_id = %s", (int(pid),)) or {})
