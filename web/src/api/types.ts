/** The API bodies (spec section 6). The snapshot files hold the same shapes. */

export type RunType = 'training' | 'scoring' | 'labels';
export type RunStatus = 'running' | 'completed' | 'failed';
export type PaneState = 'WAITING' | 'RUNNING' | 'OK' | 'WARN' | 'CRITICAL' | 'FAILED' | 'BLOCKED' | 'NOT IN RUN';
export type Level = 'ok' | 'warn' | 'critical' | 'error';
export type Scalar = number | string | boolean | null;
export type Row = Record<string, Scalar>;

export interface HealthBody {
  ok: boolean;
  version: string;
  database: 'ok' | 'unavailable';
  model: { version: string; threshold: number; medium_floor: number } | null;
}
export interface MetaBody {
  format: string;
  snapshot_of: string;
  code_version: string | null;
  model_version: string;
  project_run_id: string;
  runs: string[];
  lineage_ids: number[];
}

export interface ProjectFile { format: string; training: string; scoring: string | null; labels: string | null; status: string; blocked_by: string | null }
export interface RequestFile { kind: string; tune: boolean; scenario: string; pace_seconds: number }
export interface RunSummary {
  run_id: string;
  batch_run_id: string;
  run_type: RunType;
  status: RunStatus;
  started_at: string;
  completed_at: string | null;
  as_of_date: string | null;
  failed_stage: string | null;
  failed_step: string | null;
  is_project: boolean;
  project: ProjectFile | null;
  request: RequestFile | null;
}
export interface RunsBody { runs: RunSummary[]; running: string | null; latest_project: string | null; default: string | null }

export interface Step { name: string; status: string; detail: string }
export interface Pane {
  name: string;
  number: number;
  state: PaneState;
  run_id: string | null;
  duration_ms: number | null;
  duration_text: string | null;
  steps: Step[];
  inputs: string[];
  measures: { key: string; text: string }[];
  decisions: string[];
  outputs: string[];
  handoff: string[];
  warnings: string[];
  error: string | null;
  blocked_by: string | null;
  will_read: string[];
  will_write: string[];
}
export interface Preview {
  path: string;
  kind: 'table' | 'json' | 'markdown' | 'binary' | 'changed' | 'withheld' | 'missing';
  columns?: string[];
  rows?: Scalar[][];
  total_rows?: number;
  json?: unknown;
  text?: string;
  bytes?: number;
}
export interface DriftRow { feature: string; kind: string; psi: number; status: string; n_rows: number }
export interface Drawer {
  run_id: string;
  stage: string;
  decisions: { subject: string; decision: string; evidence: string }[];
  checks: { name: string; status: string; value: string; expected: string }[];
  changed: string[];
  preview: Preview | null;
  drift: { rows: DriftRow[]; bands: string | null } | null;
}
export interface RunDetail {
  run: RunSummary;
  kind: 'project' | RunType;
  status: RunStatus;
  failed: { stage: string | null; step: string | null; message: string | null } | null;
  linked: { training: string | null; scoring: string | null; labels: string | null };
  stages: Pane[];
  labels: Pane[] | null;
  drawers: Record<string, Drawer>;
}
export interface ReplayEvent { run_id: string; seq: number; stage: string; kind: 'stage_start' | 'step' | 'stage_end'; step: string | null; level: string; message: string }
export interface ReplayFrame { t_ms: number; event: ReplayEvent | null; pane: Pane }
export interface ReplayBody { run_id: string; initial: Pane[]; frames: ReplayFrame[]; final_status: RunStatus; labels: Pane[] | null }
export interface RequestsBody {
  pending_age_seconds: number | null;
  watcher_timeout_seconds: number;
  kinds: string[];
  scenarios: string[];
  pace_choices: number[];
  default_pace: number;
  max_pace_seconds: number;
}
export interface RunRequest { kind: string; tune: boolean; scenario: string; pace_seconds: number }

export interface Alert { rule: string; level: string; subject: string; value: number | null; threshold: string; message: string }
export interface MetricBlock { auc_roc?: number; recall?: number; precision?: number; n_samples?: number; n_churned?: number; flagged?: number; true_positives?: number }
export interface Bound { bound: number; met: boolean; value: number }
export interface ResultsBody {
  format: string;
  dataset: {
    raw_rows: number; raw_churned: number; copies_removed: number; customers: number; churners: number;
    churn_rate: number; tenure0_churners: number; train_rows: number; val_rows: number; test_rows: number; run_dir: string;
  } | null;
  model: {
    version: string; threshold: number; medium_floor: number; threshold_method: string;
    rows: { train: number; val: number; test: number };
    val?: MetricBlock; val_scoreable?: MetricBlock; test?: MetricBlock; test_scoreable?: MetricBlock;
    test_bounds: { recall: Bound; precision: Bound } | null;
  };
  last_scoring: Row | null;
  scoring_runs: Row[];
  last_cohort: Row | null;
}
export interface LatestScoring {
  run_id: string; as_of_date: string; scored: number; tiers: { HIGH: number; MEDIUM: number; LOW: number };
  onboarding: number; call_list: number; expected_loss_eur: number; loss_per_customer_eur: number;
  rows_received: number; rows_quarantined: number; level: Level | null; alerts: Alert[];
}
export interface StageCard {
  name: string; number: number; level: Level; state: PaneState; model_version: string | null;
  metrics: Record<string, Scalar>; tested_columns?: number | null;
  /** the manifest's warnings, word for word (why a stage ended in WARN or CRITICAL) */
  warnings?: string[];
}
export interface OverviewBody { results: ResultsBody | null; latest_scoring: LatestScoring | null; project_run_id: string | null; stages: StageCard[] }

export interface MetricSet {
  n_samples: number; n_churned: number; auc_roc: number; pr_auc: number; recall: number; precision: number; f1: number;
  true_positives: number; false_positives: number; false_negatives: number; true_negatives: number; threshold: number;
  flagged?: number; cost_eur?: number; brier_score?: number;
}
export interface TrainingBody {
  run_id: string;
  source: 'production' | 'latest';
  model_version: string | null;
  cleaning: {
    level: Level | null; warnings: string[]; metrics: Record<string, Scalar>;
    report: {
      families: { count: number; sizes: Record<string, number> };
      leak: { copies_removed: number; exact_copies_removed: number; exact_pairs_kept: number; near_pairs_kept: number; cross_split_pairs: Record<string, number> };
    } | null;
    steps: Row[]; splits: Row[];
  };
  eda: {
    metrics: Record<string, Scalar>;
    class_balance: { rows: number; churned: number; imbalance_ratio: number; severity: string; strategy: string; rationale: string } | null;
    numeric: Row[]; categorical: Row[]; drop_candidates: Row[]; vif: Row[];
  };
  features: {
    metrics: Record<string, Scalar>;
    groups: { inputs: number; raw: number; engineered: number; one_hot: number; target_encoded: number };
    decisions: Row[]; dictionary: Row[]; tests: Row[];
  };
  model: {
    metrics: Record<string, Scalar>; duration_ms: number | null;
    params: { source: string; version: string; params: Record<string, Scalar>; tuning: unknown } | null;
    thresholds: { decision_threshold: number; method: string; recall_at_threshold: number; medium_floor: number; criteria: Record<string, number> } | null;
    curve: { threshold: number; precision: number; recall: number; flagged: number }[];
    train_val: { train_auc: number | null; auc_gap: number | null };
    shap: { method: string; sample: number; seed: number; top: { feature: string; mean_abs_shap: number }[] } | null;
    mlflow: { status: string; run_id: string; experiment: string } | null;
  };
  registry: {
    /** where the model is now (the manifest's registered_stage is the stage at registration) */
    stage_now?: string | null;
    level: Level | null; warnings: string[]; metrics: Record<string, Scalar>;
    gates: { passed: boolean; gates: { name: string; value: number; limit: number; passed: boolean }[]; warnings: { name: string; value: number; limit: number; message: string }[] } | null;
    sets: { val: MetricSet | null; val_scoreable: MetricSet | null; test: MetricSet | null; test_scoreable: MetricSet | null };
    costs: Row[];
    golden: { status: string | null; golden: string | null; compared: number | null };
    /** the newest completed training run that re-trained this version and compared it with the pinned golden file
     * (the production run may predate the golden file) */
    golden_reproduced?: { run_id: string; status: string | null; compared: number | null; passed: number; failed: number } | null;
  };
  missing: string[];
}
export interface EdaBody {
  dataset_sha256: string; split: 'train'; cramers_v_rule: number; tenure_bucket: number;
  tenure_segments: { tenure_from: number; tenure_to: number; n: number; churned: number; churn_rate: number }[];
  tenure0: { n: number; churned: number; rate: number | null }; churn_rate: number | null;
  /** training rows with no tenure: in no segment */
  tenure_unknown?: { n: number; churned: number };
}
export interface ModelRow {
  version: string; stage: string; trained_at: string; registered_at: string; promoted_at: string | null;
  decision_threshold: number; threshold_method: string; medium_floor: number; metrics: Record<string, MetricBlock>;
  gate_results: unknown; gates_passed: boolean; cost_fn_eur: number; cost_fp_eur: number; train_rows: number;
  val_rows: number; test_rows: number; mlflow_run_id: string | null; artifact_dir: string; model_sha256: string;
  /** the batch run that trained it */
  trained_by_run_id?: string | null;
}
export interface ModelBody {
  production: ModelRow | null;
  registry: { version: string; stage: string; registered_at: string; promoted_at: string | null; archived_at: string | null; model_sha256: string }[];
  registry_events: { created_at: string; message: string }[];
  shap: { method: string; sample: number; seed: number; top: { feature: string; mean_abs_shap: number }[] } | null;
}
export interface CallRow {
  rank: number; customer_id: string; probability: number; tier: string; reasons: string[]; rule_id: string;
  action: string; channel: string; owner: string; expected_loss_eur: number; cost_eur: number;
}
export interface RiskBody {
  run_id: string; as_of_date: string; model_version: string | null; threshold: number | null; medium_floor: number | null;
  scored: number; tiers: { HIGH: number; MEDIUM: number; LOW: number; ONBOARDING: number }; loss_per_customer_eur: number;
  call_list: CallRow[]; call_list_total: { customers: number; expected_loss_eur: number };
  campaigns: { rule_id: string; action: string; customers: number; total_offer_cost_eur: number; cost_basis: string }[];
  offer_cost_eur: number; offer_rules: number;
  onboarding: { customers: Row[]; rule: { rule_id: string; action: string; owner: string } | null };
}
export interface TrendRun {
  run_id: string; as_of_date: string; completed_at: string; customers_scored: number; high_count: number;
  medium_count: number; low_count: number; onboarding_count: number; share_high: number; drift_alert: boolean;
  max_psi: number | null; max_psi_feature: string | null; alerts_raised: number;
  /** the model that scored this run */
  model_version?: string | null;
}
export interface TrendBody { runs: TrendRun[] }
export interface HeartbeatRun {
  run_id: string; run_type: RunType; status: RunStatus; started_at: string; rows_received: number | null;
  rows_quarantined: number | null; customers_scored: number | null; onboarding_count: number | null;
  cooldown_skipped: number | null; outcomes_loaded: number | null; alerts_raised: number | null;
  duration_seconds: number | null; model_version: string | null; level: Level | null;
}
export interface MonitoringBody {
  run_id: string; as_of_date: string; level: Level | null; exit_code: number | null; alerts: Alert[];
  bands: { psi: { warning: number; critical: number }; quarantine_rate: { warning: number; critical: number }; performance: { warning_drop: number; critical_drop: number; min_churners: number } };
  drift: DriftRow[];
  prediction: { score_psi: number | null; score_psi_status: string | null; flagged_share: number | null; flagged_share_reference: number | null; mean_probability: number | null };
  schema: Row[];
  quarantine: { rows_received: number; rows_quarantined: number; rows: { row_number: number; customer_id: string; failed_checks: unknown }[] };
  reference: { recall: number; precision: number; n_samples?: number; n_churned?: number; flagged?: number; true_positives?: number } | null;
  heartbeat: { completed: number; failed: number; last_finished: string | null; runs: HeartbeatRun[] };
  steady_note: string;
}
export interface Cohort {
  cohort_run_id: string; run_id: string; as_of_date: string; n_labelled: number; n_churned: number; tp: number; fp: number;
  fn: number; tn: number; recall: number | null; precision: number | null; business_cost_eur: number;
  /** the model that scored this cohort, its scoreable-test reference and the monitor grade against it */
  run_dir?: string; model_version?: string | null; ref_recall?: number | null; ref_precision?: number | null;
  recall_status?: string | null; precision_status?: string | null; status?: string | null;
  /** the reference's basis (scoreable test set of that model), when the body carries it */
  ref_n_samples?: number | null; ref_n_churned?: number | null; ref_flagged?: number | null; ref_true_positives?: number | null;
}
export interface CohortsBody {
  cohorts: Cohort[];
  latest_labels: { run_id: string; cohort_run_id: string; auc_roc: number | null; brier: number | null; outcomes_loaded: number | null; linked: number | null; unlinked: number | null; deactivated: number | null } | null;
  waiting: string[];
}
/** `type` names an enum by its type (information_schema says USER-DEFINED); `enum` lists its labels in order. */
export interface Column { name: string; type: string; enum?: string[] | null; nullable: boolean; pk: boolean; fk: { table: string; column: string } | null }
export interface DbTable {
  name: string; columns: Column[]; primary_key: string[]; foreign_keys: { column: string; table: string; ref_column: string }[];
  rows: number; insert_only: boolean; writers: string[]; has_run_filter: boolean;
  /** writes the stage contracts do not list: the runner opens a batch_runs row for every run and logs every stage */
  runner_writes?: 'opens_every_run' | 'logs_every_stage' | null;
}
export interface DbView { name: string; columns: Column[]; reads: string[]; rows: number }
export interface DbSchemaBody { tables: DbTable[]; views: DbView[] }
export interface DbRowsBody { object: string; total: number; limit: number; run: string | null; columns: string[]; rows: Scalar[][] }
export type LineageRow = Record<string, Scalar>;
