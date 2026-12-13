-- 0001: enums and the five tables P1 needs (STAGE_PIPELINE_PLAN.md 10.1; RESTRUCTURE_PLAN.md 5.2-5.3).
-- Append-only: never edit after it is applied; later phases add 0004_... files.

CREATE TYPE gender AS ENUM ('Male', 'Female');
CREATE TYPE marital_status AS ENUM ('Single', 'Married', 'Divorced');
CREATE TYPE payment_mode AS ENUM ('COD', 'Credit Card', 'Debit Card', 'E wallet', 'UPI');
CREATE TYPE login_device AS ENUM ('Mobile Phone', 'Computer');
CREATE TYPE order_category AS ENUM ('Grocery', 'Fashion', 'Mobile', 'Laptop & Accessory', 'Others');
CREATE TYPE data_split AS ENUM ('train', 'val', 'test');
CREATE TYPE run_type AS ENUM ('training', 'scoring', 'labels');
CREATE TYPE run_trigger AS ENUM ('file_arrival', 'manual');
CREATE TYPE run_status AS ENUM ('running', 'completed', 'failed');
CREATE TYPE model_stage AS ENUM ('candidate', 'staging', 'production', 'archived', 'rejected');
CREATE TYPE event_level AS ENUM ('info', 'ok', 'warn', 'critical', 'error');

-- 1. training_rows: the kept rows the model learns from (nulls kept, split assigned by stage 1). Insert-only.
CREATE TABLE training_rows (
    dataset_sha256                   char(64)       NOT NULL,
    source_row_id                    integer        NOT NULL,
    split                            data_split     NOT NULL,
    churned                          boolean        NOT NULL,
    gender                           gender         NOT NULL,
    city_tier                        smallint       NOT NULL CHECK (city_tier BETWEEN 1 AND 3),
    marital_status                   marital_status NOT NULL,
    preferred_payment_mode           payment_mode   NOT NULL,
    preferred_login_device           login_device   NOT NULL,
    preferred_order_cat              order_category NOT NULL,
    tenure_months                    numeric(5,1)   CHECK (tenure_months >= 0),
    order_count                      smallint       CHECK (order_count >= 0),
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
    loaded_at                        timestamptz    NOT NULL DEFAULT now(),
    PRIMARY KEY (dataset_sha256, source_row_id)
);

-- 2. feature_stats: one row per feature (a copy for the dashboard; stage files are the truth). Upserted.
CREATE TABLE feature_stats (
    dataset_sha256   char(64)         NOT NULL,
    feature          text             NOT NULL,
    kind             text             NOT NULL CHECK (kind IN ('numeric', 'categorical', 'engineered')),
    computed_on      text             NOT NULL CHECK (computed_on IN ('train', 'val', 'test', 'all')),
    test             text             CHECK (test IN ('mann_whitney', 'chi2')),
    statistic        double precision,
    p_value          double precision,
    effect_size_name text             CHECK (effect_size_name IN ('cohens_d', 'cramers_v')),
    effect_size      double precision,
    effect_band      text             CHECK (effect_band IN ('negligible', 'small', 'medium', 'large',
                                                             'weak', 'moderate', 'strong')),
    churn_mean       double precision,
    stay_mean        double precision,
    decision         text             CHECK (decision IN ('target_encode', 'one_hot', 'passthrough', 'scale',
                                                          'keep_engineered')),
    decision_reason  text,
    narrative        text,
    details          jsonb            NOT NULL DEFAULT '{}'::jsonb,
    computed_at      timestamptz      NOT NULL DEFAULT now(),
    PRIMARY KEY (dataset_sha256, feature)
);

-- 3. model_versions: the staged registry (created before batch_runs, which references it).
CREATE TABLE model_versions (
    model_version_id         integer          GENERATED ALWAYS AS IDENTITY PRIMARY KEY,
    version                  text             NOT NULL UNIQUE CHECK (version ~ '^v[0-9]+\.[0-9]+\.[0-9]+$'),
    stage                    model_stage      NOT NULL DEFAULT 'candidate',
    algorithm                text             NOT NULL,
    artifact_dir             text             NOT NULL CHECK (artifact_dir !~ '^/' AND artifact_dir !~ '\.\.'),
    manifest_sha256          char(64)         NOT NULL,
    model_sha256             char(64)         NOT NULL,
    bundle_sha256            char(64)         NOT NULL,
    reference_profile_sha256 char(64)         NOT NULL,
    feature_set_sha256       char(64)         NOT NULL,
    decision_threshold       double precision NOT NULL CHECK (decision_threshold > 0 AND decision_threshold < 1),
    threshold_method         text             NOT NULL CHECK (threshold_method IN
                                                  ('recall_target_and_precision_floor', 'precision_floor_only')),
    medium_floor             double precision NOT NULL,
    cost_fn_eur              numeric(8,2)     NOT NULL,
    cost_fp_eur              numeric(8,2)     NOT NULL,
    metrics                  jsonb            NOT NULL,
    gate_results             jsonb            NOT NULL,
    gates_passed             boolean          NOT NULL,
    params                   jsonb            NOT NULL,
    train_rows               integer          NOT NULL,
    val_rows                 integer          NOT NULL,
    test_rows                integer          NOT NULL,
    data_source_sha256       char(64)         NOT NULL,
    mlflow_run_id            text,
    git_sha                  text,
    trained_at               timestamptz      NOT NULL,
    registered_at            timestamptz      NOT NULL DEFAULT now(),
    promoted_at              timestamptz,
    archived_at              timestamptz,
    CHECK (medium_floor < decision_threshold),
    CHECK (stage NOT IN ('staging', 'production') OR gates_passed),
    CHECK (stage <> 'production' OR promoted_at IS NOT NULL),
    CHECK (stage <> 'archived' OR archived_at IS NOT NULL),
    UNIQUE (model_version_id, decision_threshold, medium_floor)
);
CREATE UNIQUE INDEX model_versions_one_production ON model_versions (stage) WHERE stage = 'production';

-- 4. batch_runs: one row per run (training, scoring, labels).
CREATE TABLE batch_runs (
    batch_run_id       uuid        PRIMARY KEY DEFAULT gen_random_uuid(),
    run_type           run_type    NOT NULL,
    triggered_by       run_trigger NOT NULL,
    status             run_status  NOT NULL DEFAULT 'running',
    run_dir            text        CHECK (run_dir ~ '^runs/[0-9]{8}-[0-9]{6}_(training|scoring|labels)_[0-9a-f]{8}/$'),
    failed_stage       text        CHECK (failed_stage IN ('stage0-ingest', 'stage1-data_cleaning', 'stage2-eda',
                                       'stage3-feature_engineering', 'stage4-training', 'stage5-evaluation_registry',
                                       'stage6-batch_scoring', 'stage7-monitoring', 'stage8-reporting')),
    failed_step        text,
    error_message      text,
    as_of_date         date,
    source_file        text,
    source_sha256      char(64),
    model_version_id   integer     REFERENCES model_versions,
    config_sha256      char(64),
    code_version       text,
    started_at         timestamptz NOT NULL DEFAULT now(),
    completed_at       timestamptz,
    duration_seconds   integer     GENERATED ALWAYS AS (EXTRACT(EPOCH FROM (completed_at - started_at))::integer) STORED,
    rows_received      integer,
    rows_quarantined   integer,
    rows_loaded        integer,
    customers_eligible integer,
    customers_scored   integer,
    onboarding_count   integer,
    cooldown_skipped   integer,
    high_count         integer,
    medium_count       integer,
    low_count          integer,
    outcomes_loaded    integer,
    outcomes_skipped   integer,
    max_psi_feature    text,
    max_psi            double precision,
    drift_alert        boolean,
    alerts_raised      smallint,
    CHECK (status <> 'failed' OR (error_message IS NOT NULL AND (failed_stage IS NOT NULL OR failed_step = 'reap'))),
    CHECK (status = 'running' OR completed_at IS NOT NULL),
    CHECK (run_type <> 'training' OR (rows_received IS NULL AND customers_scored IS NULL AND high_count IS NULL
                                      AND outcomes_loaded IS NULL)),
    CHECK (rows_received IS NULL OR rows_loaded + rows_quarantined = rows_received),
    CHECK (customers_scored IS NULL OR customers_eligible IS NULL OR customers_scored <= customers_eligible)
);
CREATE UNIQUE INDEX batch_runs_one_running ON batch_runs (status) WHERE status = 'running';
CREATE UNIQUE INDEX batch_runs_source_once ON batch_runs (source_sha256)
    WHERE status <> 'failed' AND run_type <> 'training';
CREATE INDEX batch_runs_started ON batch_runs (started_at DESC);

ALTER TABLE model_versions ADD COLUMN trained_by_run_id uuid REFERENCES batch_runs;

-- 5. pipeline_events: the glass-box log. Insert-only.
CREATE TABLE pipeline_events (
    event_id         bigint      GENERATED ALWAYS AS IDENTITY PRIMARY KEY,
    batch_run_id     uuid        REFERENCES batch_runs,
    model_version_id integer     REFERENCES model_versions,
    seq              integer,
    stage            text        CHECK (stage IN ('stage0-ingest', 'stage1-data_cleaning', 'stage2-eda',
                                     'stage3-feature_engineering', 'stage4-training', 'stage5-evaluation_registry',
                                     'stage6-batch_scoring', 'stage7-monitoring', 'stage8-reporting')),
    kind             text        NOT NULL CHECK (kind IN ('stage_start', 'step', 'stage_end')),
    step             text,
    level            event_level NOT NULL,
    message          text        NOT NULL,
    payload          jsonb       NOT NULL DEFAULT '{}'::jsonb,
    duration_ms      integer,
    created_at       timestamptz NOT NULL DEFAULT now(),
    CHECK (batch_run_id IS NOT NULL OR model_version_id IS NOT NULL),
    CHECK ((kind = 'step') = (step IS NOT NULL)),
    CHECK (stage IS NOT NULL OR step IN ('reap', 'registry')),
    CHECK (batch_run_id IS NULL OR seq IS NOT NULL)
);
CREATE UNIQUE INDEX pipeline_events_run_seq ON pipeline_events (batch_run_id, seq) WHERE batch_run_id IS NOT NULL;
CREATE INDEX pipeline_events_model ON pipeline_events (model_version_id, created_at);
