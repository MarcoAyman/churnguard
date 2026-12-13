-- 0007: grants for the operations tables and views (RESTRUCTURE_PLAN.md 5.8). Two roles only.
GRANT SELECT, INSERT ON customers, quarantine_rows, predictions, customer_outcomes, monitor_results TO churnguard_app;
GRANT UPDATE ON customers TO churnguard_app;
GRANT SELECT ON customers, quarantine_rows, predictions, customer_outcomes, monitor_results TO churnguard_read;
GRANT SELECT ON v_customer_ml_features, v_customer_latest_risk, v_top_at_risk, v_churn_trend, v_cohort_performance,
    v_prediction_lineage TO churnguard_app, churnguard_read;
