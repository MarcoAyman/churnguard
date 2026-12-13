-- 0006: the six views (RESTRUCTURE_PLAN.md 5.4). KPI totals, heatmaps and timelines are dashboard queries.

-- The scorer's contract: one flat row per active customer, with the cooldown input.
CREATE VIEW v_customer_ml_features AS
SELECT c.customer_id, c.gender::text AS gender, c.city_tier, c.marital_status::text AS marital_status,
       c.preferred_payment_mode::text AS preferred_payment_mode,
       c.preferred_login_device::text AS preferred_login_device, c.preferred_order_cat::text AS preferred_order_cat,
       c.tenure_months, c.order_count, c.day_since_last_order, c.hour_spend_on_app, c.number_of_address,
       c.number_of_device_registered, c.coupon_used, c.cashback_amount, c.order_amount_hike_from_last_year,
       c.warehouse_to_home, c.satisfaction_score, c.complain,
       c.features_as_of, c.is_scoreable, c.last_seen_run_id,
       CASE WHEN c.is_scoreable THEN 0
            WHEN c.tenure_months < 1 THEN ceil((1 - c.tenure_months) * 30)::integer END AS days_until_scoreable,
       ls.last_scored_as_of
FROM customers c
LEFT JOIN LATERAL (SELECT max(p.as_of_date) AS last_scored_as_of FROM predictions p
                   WHERE p.customer_id = c.customer_id) ls ON true
WHERE c.is_active;

-- One row per active customer: latest prediction, its tier, ONBOARDING when not scoreable and never scored.
CREATE VIEW v_customer_latest_risk AS
SELECT c.customer_id, lp.prediction_id, lp.batch_run_id, lp.as_of_date, lp.churn_probability, lp.churn_label,
       COALESCE(lp.risk_tier, CASE WHEN NOT c.is_scoreable THEN 'ONBOARDING'::risk_tier END) AS risk_tier,
       lp.shap_top_reasons, lp.model_version_id, mv.version AS model_version, c.features_as_of, c.is_scoreable,
       c.tenure_months, c.last_seen_run_id, o.churned AS outcome_churned, o.churn_date AS outcome_churn_date
FROM customers c
LEFT JOIN LATERAL (SELECT p.* FROM predictions p WHERE p.customer_id = c.customer_id
                   ORDER BY p.as_of_date DESC, p.prediction_id DESC LIMIT 1) lp ON true
LEFT JOIN model_versions mv ON mv.model_version_id = lp.model_version_id
LEFT JOIN customer_outcomes o ON o.prediction_id = lp.prediction_id
WHERE c.is_active;

CREATE VIEW v_top_at_risk AS
SELECT row_number() OVER (ORDER BY r.churn_probability DESC, r.customer_id) AS rank, r.*
FROM v_customer_latest_risk r
WHERE r.risk_tier IN ('HIGH', 'MEDIUM')
ORDER BY r.churn_probability DESC, r.customer_id
LIMIT 20;

CREATE VIEW v_churn_trend AS
SELECT r.batch_run_id, r.run_dir, r.as_of_date, r.completed_at, r.customers_scored, r.high_count, r.medium_count,
       r.low_count, r.onboarding_count, r.high_count::double precision / NULLIF(r.customers_scored, 0) AS share_high,
       r.drift_alert, r.max_psi, r.max_psi_feature, r.alerts_raised, r.duration_seconds
FROM (SELECT * FROM batch_runs WHERE run_type = 'scoring' AND status = 'completed'
      ORDER BY completed_at DESC LIMIT 10) r
ORDER BY r.completed_at;

CREATE VIEW v_cohort_performance AS
SELECT p.batch_run_id AS cohort_batch_run_id, r.as_of_date, r.run_dir, p.model_version_id,
       count(*) AS n_labelled,
       count(*) FILTER (WHERE o.churned) AS n_churned,
       count(*) FILTER (WHERE p.churn_label AND o.churned) AS tp,
       count(*) FILTER (WHERE p.churn_label AND NOT o.churned) AS fp,
       count(*) FILTER (WHERE NOT p.churn_label AND o.churned) AS fn,
       count(*) FILTER (WHERE NOT p.churn_label AND NOT o.churned) AS tn,
       (count(*) FILTER (WHERE p.churn_label AND o.churned))::double precision
           / NULLIF(count(*) FILTER (WHERE o.churned), 0) AS recall,
       (count(*) FILTER (WHERE p.churn_label AND o.churned))::double precision
           / NULLIF(count(*) FILTER (WHERE p.churn_label), 0) AS "precision",
       (count(*) FILTER (WHERE NOT p.churn_label AND o.churned)) * max(mv.cost_fn_eur)
           + (count(*) FILTER (WHERE p.churn_label AND NOT o.churned)) * max(mv.cost_fp_eur) AS business_cost_eur
FROM predictions p
JOIN customer_outcomes o ON o.prediction_id = p.prediction_id
JOIN batch_runs r ON r.batch_run_id = p.batch_run_id
JOIN model_versions mv ON mv.model_version_id = p.model_version_id
GROUP BY p.batch_run_id, r.as_of_date, r.run_dir, p.model_version_id;

CREATE VIEW v_prediction_lineage AS
SELECT p.prediction_id, p.customer_id, p.as_of_date, p.churn_probability, p.risk_tier,
       r.batch_run_id, r.run_dir, r.source_file, r.source_sha256, r.config_sha256, r.code_version,
       mv.version AS model_version, mv.model_sha256, mv.bundle_sha256, mv.reference_profile_sha256,
       mv.feature_set_sha256, mv.mlflow_run_id, mv.git_sha, mv.data_source_sha256, mv.trained_by_run_id,
       o.churned AS outcome_churned, o.churn_date AS outcome_churn_date, o.window_start, o.window_end
FROM predictions p
JOIN batch_runs r ON r.batch_run_id = p.batch_run_id
JOIN model_versions mv ON mv.model_version_id = p.model_version_id
LEFT JOIN customer_outcomes o ON o.prediction_id = p.prediction_id;
