-- 0004: operations enums, tier_of() and the five operations tables (RESTRUCTURE_PLAN.md 5.2-5.5,
-- STAGE_PIPELINE_PLAN.md 10.1). Append-only. No monitoring threshold lives in the DDL (5.1).
CREATE EXTENSION IF NOT EXISTS btree_gist;

CREATE TYPE risk_tier AS ENUM ('HIGH', 'MEDIUM', 'LOW', 'ONBOARDING');
CREATE TYPE monitor_kind AS ENUM ('data_drift', 'schema_drift', 'prediction_drift', 'performance');
CREATE TYPE monitor_status AS ENUM ('none', 'warning', 'critical', 'insufficient_data');
CREATE TYPE outcome_source AS ENUM ('simulated', 'observed', 'manual');

-- The only place a tier is computed: HIGH from the threshold, MEDIUM from the floor, else LOW.
CREATE FUNCTION tier_of(p double precision, threshold double precision, medium_floor double precision)
RETURNS risk_tier LANGUAGE sql IMMUTABLE STRICT PARALLEL SAFE AS $$
    SELECT CASE WHEN p >= threshold THEN 'HIGH'::risk_tier
                WHEN p >= medium_floor THEN 'MEDIUM'::risk_tier
                ELSE 'LOW'::risk_tier END
$$;

-- 3. customers: who the customer is and their latest state. Upserted by stage 6, deactivated by stage 7.
CREATE TABLE customers (
    customer_id                      text           PRIMARY KEY CHECK (customer_id ~ '^[A-Za-z0-9_-]{1,40}$'),
    gender                           gender         NOT NULL,
    city_tier                        smallint       NOT NULL CHECK (city_tier BETWEEN 1 AND 3),
    marital_status                   marital_status NOT NULL,
    preferred_payment_mode           payment_mode   NOT NULL,
    preferred_login_device           login_device   NOT NULL,
    preferred_order_cat              order_category NOT NULL,
    tenure_months                    numeric(5,1)   NOT NULL CHECK (tenure_months >= 0),
    order_count                      smallint       NOT NULL CHECK (order_count >= 0),
    day_since_last_order             smallint       CHECK (day_since_last_order >= 0),
    hour_spend_on_app                numeric(4,1)   CHECK (hour_spend_on_app BETWEEN 0 AND 24),
    number_of_address                smallint       NOT NULL CHECK (number_of_address >= 1),
    number_of_device_registered      smallint       NOT NULL CHECK (number_of_device_registered >= 1),
    coupon_used                      smallint       CHECK (coupon_used >= 0),
    cashback_amount                  numeric(10,2)  NOT NULL CHECK (cashback_amount >= 0),
    order_amount_hike_from_last_year numeric(6,2),
    warehouse_to_home                numeric(6,1)   CHECK (warehouse_to_home > 0),
    satisfaction_score               smallint       NOT NULL CHECK (satisfaction_score BETWEEN 1 AND 5),
    complain                         boolean        NOT NULL,
    features_as_of                   date           NOT NULL,
    is_scoreable                     boolean        GENERATED ALWAYS AS (tenure_months >= 1 AND order_count >= 1) STORED,
    is_active                        boolean        NOT NULL DEFAULT true,
    deactivated_at                   timestamptz,
    first_seen_run_id                uuid           NOT NULL REFERENCES batch_runs,
    last_seen_run_id                 uuid           NOT NULL REFERENCES batch_runs,
    created_at                       timestamptz    NOT NULL DEFAULT now(),
    updated_at                       timestamptz    NOT NULL DEFAULT now(),
    CHECK (is_active = (deactivated_at IS NULL))
);
CREATE INDEX customers_scoreable_active ON customers (is_scoreable) WHERE is_active;
CREATE INDEX customers_last_seen ON customers (last_seen_run_id);

-- 5. quarantine_rows: rows the contract refused. Insert-only.
CREATE TABLE quarantine_rows (
    quarantine_id  bigint      GENERATED ALWAYS AS IDENTITY PRIMARY KEY,
    batch_run_id   uuid        NOT NULL REFERENCES batch_runs,
    row_number     integer     NOT NULL CHECK (row_number >= 2),
    customer_id    text,
    raw_record     jsonb       NOT NULL,
    failed_checks  jsonb       NOT NULL CHECK (jsonb_typeof(failed_checks) = 'array'
                                               AND jsonb_array_length(failed_checks) > 0),
    quarantined_at timestamptz NOT NULL DEFAULT now()
);
CREATE INDEX quarantine_rows_run ON quarantine_rows (batch_run_id);

-- 6. predictions: every score ever made. Insert-only; tier and label generated; thresholds pinned to the model.
CREATE TABLE predictions (
    prediction_id     bigint           GENERATED ALWAYS AS IDENTITY PRIMARY KEY,
    batch_run_id      uuid             NOT NULL REFERENCES batch_runs,
    customer_id       text             NOT NULL REFERENCES customers,
    model_version_id  integer          NOT NULL,
    as_of_date        date             NOT NULL,
    churn_probability double precision NOT NULL CHECK (churn_probability BETWEEN 0 AND 1),
    threshold_used    double precision NOT NULL,
    medium_floor_used double precision NOT NULL,
    churn_label       boolean          GENERATED ALWAYS AS (churn_probability >= threshold_used) STORED,
    risk_tier         risk_tier        GENERATED ALWAYS AS (tier_of(churn_probability, threshold_used,
                                                                    medium_floor_used)) STORED,
    shap_top_reasons  jsonb            NOT NULL CHECK (jsonb_typeof(shap_top_reasons) = 'array'
                                                       AND jsonb_array_length(shap_top_reasons) <= 3),
    features_snapshot jsonb            NOT NULL CHECK (jsonb_typeof(features_snapshot) = 'object'),
    predicted_at      timestamptz      NOT NULL DEFAULT now(),
    UNIQUE (batch_run_id, customer_id),
    FOREIGN KEY (model_version_id, threshold_used, medium_floor_used)
        REFERENCES model_versions (model_version_id, decision_threshold, medium_floor)
);
CREATE INDEX predictions_customer_asof ON predictions (customer_id, as_of_date DESC);
CREATE INDEX predictions_run ON predictions (batch_run_id);

-- 7. customer_outcomes: ground truth per closed 30-day window. Insert-only; windows never overlap.
CREATE TABLE customer_outcomes (
    outcome_id          bigint         GENERATED ALWAYS AS IDENTITY PRIMARY KEY,
    customer_id         text           NOT NULL REFERENCES customers,
    prediction_id       bigint         UNIQUE REFERENCES predictions,
    window_start        date           NOT NULL,
    window_end          date           NOT NULL,
    churned             boolean        NOT NULL,
    churn_date          date,
    source              outcome_source NOT NULL,
    observed_at         timestamptz    NOT NULL,
    labels_batch_run_id uuid           NOT NULL REFERENCES batch_runs,
    CHECK (window_end > window_start),
    CHECK (churned = (churn_date IS NOT NULL)),
    EXCLUDE USING gist (customer_id WITH =, daterange(window_start, window_end, '[)') WITH &&)
);
CREATE INDEX customer_outcomes_customer ON customer_outcomes (customer_id, window_start DESC);

-- 9. monitor_results: one row per monitored number. Insert-only. Status written by code from pipeline.yaml.
CREATE TABLE monitor_results (
    result_id           bigint           GENERATED ALWAYS AS IDENTITY PRIMARY KEY,
    batch_run_id        uuid             NOT NULL REFERENCES batch_runs,
    cohort_batch_run_id uuid             REFERENCES batch_runs,
    model_version_id    integer          REFERENCES model_versions,
    monitor             monitor_kind     NOT NULL,
    subject             text             NOT NULL,
    metric              text             NOT NULL CHECK (metric IN ('psi', 'missing_rate', 'unseen_share',
                                             'quarantine_rate', 'column_missing', 'column_added', 'flagged_share',
                                             'mean_probability', 'recall', 'precision', 'auc_roc', 'brier',
                                             'business_cost_eur', 'n_labelled', 'n_churned')),
    value               double precision,
    reference_value     double precision,
    n_rows              integer,
    status              monitor_status   NOT NULL,
    details             jsonb            NOT NULL DEFAULT '{}'::jsonb,
    created_at          timestamptz      NOT NULL DEFAULT now(),
    CHECK (monitor <> 'performance' OR cohort_batch_run_id IS NOT NULL),
    UNIQUE NULLS NOT DISTINCT (batch_run_id, monitor, subject, metric, cohort_batch_run_id)
);
CREATE INDEX monitor_results_lookup ON monitor_results (monitor, subject, created_at DESC);
