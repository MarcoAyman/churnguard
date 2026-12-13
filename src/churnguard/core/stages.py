"""THE list of the nine ChurnGuard stages (STAGE_PIPELINE_PLAN.md sections 2.1, 4 and 6.2).

The runner, the CLI, the terminal renderer and the migration test read this module. A stage has two
spellings: the hyphen form (run folders, YAML keys, pipeline_events.stage, block headers) and the
underscore form (Python package and test folder only).
"""

from __future__ import annotations

from dataclasses import dataclass

RUN_KINDS: dict[str, tuple[int, ...]] = {
    "training": (0, 1, 2, 3, 4, 5),
    "scoring": (6, 7, 8),
    "labels": (7, 8),
}
NO_STAGE_STEPS: tuple[str, ...] = ("reap", "registry")


@dataclass(frozen=True)
class StageSpec:
    number: int
    name: str
    config_files: tuple[str, ...]
    run_kinds: tuple[str, ...]
    reads: tuple[str, ...]
    steps: tuple[str, ...]
    writes: tuple[str, ...]  # files in the stage folder besides manifest.json (optional files not listed)
    db_writes: tuple[str, ...]
    next_stage: str | None

    @property
    def package(self) -> str:
        return self.name.replace("-", "_")

    @property
    def short(self) -> str:
        return self.name.split("-", 1)[0]


_MODEL = ("config/model.yaml",)
_PIPELINE = ("config/pipeline.yaml",)

STAGES: tuple[StageSpec, ...] = (
    StageSpec(
        0,
        "stage0-ingest",
        _MODEL,
        ("training",),
        reads=("data/raw/E_Commerce_Dataset.xlsx",),
        steps=("check_file", "sha256", "read_sheet", "profile", "write"),
        writes=("raw.parquet", "raw_profile.json"),
        db_writes=(),
        next_stage="stage1-data_cleaning",
    ),
    StageSpec(
        1,
        "stage1-data_cleaning",
        _MODEL,
        ("training",),
        reads=("stage0-ingest/raw.parquet",),
        steps=(
            "schema",
            "inspect",
            "dedupe_id",
            "aliases",
            "clip",
            "reject",
            "canonical",
            "validate",
            "families",
            "dedupe_families",
            "split",
            "load",
        ),
        writes=(
            "clean.parquet",
            "cleaning_report.json",
            "cleaning_steps.csv",
            "duplicate_families.csv",
            "split_summary.csv",
        ),
        db_writes=("training_rows",),
        next_stage="stage2-eda",
    ),
    StageSpec(
        2,
        "stage2-eda",
        _MODEL,
        ("training",),
        reads=("training_rows (split = train)",),
        steps=(
            "sanity",
            "class_balance",
            "numeric_tests",
            "categorical_tests",
            "correlation_vif",
            "cohorts",
            "drop_candidates",
            "publish",
        ),
        writes=(
            "class_balance.json",
            "numeric_tests.csv",
            "categorical_tests.csv",
            "category_churn_rates.csv",
            "correlation_matrix.csv",
            "vif.csv",
            "cohorts.csv",
            "drop_candidates.csv",
        ),
        db_writes=("feature_stats",),
        next_stage="stage3-feature_engineering",
    ),
    StageSpec(
        3,
        "stage3-feature_engineering",
        _MODEL,
        ("training",),
        reads=(
            "training_rows (all splits)",
            "stage2-eda/categorical_tests.csv",
            "stage2-eda/numeric_tests.csv",
            "stage2-eda/drop_candidates.csv",
            "stage2-eda/cohorts.csv",
        ),
        steps=(
            "decide",
            "impute_fit",
            "engineer_fit",
            "transform",
            "preprocess_fit",
            "check_inputs",
            "test_features",
            "save_bundle",
            "publish",
        ),
        writes=(
            "decisions.csv",
            "feature_dictionary.csv",
            "fitted_transforms.json",
            "feature_bundle.json",
            "feature_set.json",
            "engineered_train.parquet",
            "engineered_val.parquet",
            "engineered_test.parquet",
            "model_inputs_train.parquet",
            "model_inputs_val.parquet",
            "model_inputs_test.parquet",
            "engineered_feature_tests.csv",
        ),
        db_writes=("feature_stats",),
        next_stage="stage4-training",
    ),
    StageSpec(
        4,
        "stage4-training",
        _MODEL,
        ("training",),
        reads=(
            "stage3-feature_engineering/model_inputs_train.parquet",
            "stage3-feature_engineering/model_inputs_val.parquet",
            "stage3-feature_engineering/feature_set.json",
            "stage3-feature_engineering/feature_bundle.json",
            "training_rows (train, val)",
        ),
        steps=(
            "scale_pos_weight",
            "hyperparameters",
            "fit",
            "predict",
            "threshold",
            "threshold_curve",
            "medium_floor",
            "val_metrics",
            "shap_global",
            "reference_profile",
            "mlflow_log",
        ),
        writes=(
            "model.ubj",
            "params.json",
            "thresholds.json",
            "threshold_curve.csv",
            "val_predictions.parquet",
            "train_val_metrics.json",
            "shap_summary.json",
            "reference_profile.json",
            "mlflow_run.json",
        ),
        db_writes=(),
        next_stage="stage5-evaluation_registry",
    ),
    StageSpec(
        5,
        "stage5-evaluation_registry",
        _MODEL,
        ("training",),
        reads=(
            "stage4-training/ (all files)",
            "stage3-feature_engineering/model_inputs_test.parquet",
            "stage3-feature_engineering/feature_bundle.json",
            "training_rows (test)",
            "stage1-data_cleaning/cleaning_report.json",
            "model_versions",
        ),
        steps=(
            "gates",
            "test_once",
            "cost",
            "fairness",
            "golden_check",
            "registry_copy",
            "register",
            "model_card",
            "finish",
        ),
        writes=(
            "gate_results.json",
            "test_predictions.parquet",
            "test_metrics.json",
            "cost_report.csv",
            "fairness.csv",
            "golden_check.json",
            "model_card.md",
        ),
        db_writes=("model_versions", "pipeline_events"),
        next_stage="stage6-batch_scoring",
    ),
    StageSpec(
        6,
        "stage6-batch_scoring",
        _PIPELINE,
        ("scoring",),
        reads=("landing/incoming/customers_<as_of>.csv", "model_versions (production)", "models/registry/vX.Y.Z/"),
        steps=("land", "validate", "quarantine", "load", "select_model", "eligibility", "score", "write"),
        writes=(
            "landing_receipt.json",
            "contract_report.json",
            "quarantine_rows.csv",
            "load_summary.json",
            "eligibility.json",
            "model_used.json",
            "predictions.csv",
            "score_summary.json",
        ),
        db_writes=("batch_runs", "quarantine_rows", "customers", "predictions"),
        next_stage="stage7-monitoring",
    ),
    StageSpec(
        7,
        "stage7-monitoring",
        _PIPELINE,
        ("scoring", "labels"),
        reads=(
            "predictions (this run)",
            "customers",
            "quarantine_rows",
            "stage6-batch_scoring/contract_report.json",
            "reference_profile.json (registry)",
            "landing/incoming/outcomes_<as_of>.csv (labels runs)",
        ),
        steps=(
            "drift_data",
            "drift_schema",
            "drift_prediction",
            "alert",
            "land_outcomes",
            "validate_outcomes",
            "labels",
            "performance",
        ),
        writes=("data_drift.csv", "schema_drift.csv", "prediction_drift.json", "alerts.json"),
        db_writes=("monitor_results", "batch_runs", "customer_outcomes", "customers"),
        next_stage="stage8-reporting",
    ),
    StageSpec(
        8,
        "stage8-reporting",
        ("config/pipeline.yaml", "config/offers.yaml"),
        ("scoring", "labels"),
        reads=(
            "v_customer_latest_risk",
            "v_top_at_risk",
            "v_churn_trend",
            "v_cohort_performance",
            "stage7-monitoring/alerts.json",
            "config/offers.yaml",
        ),
        steps=("top20", "offers", "call_list", "campaign_sizes", "onboarding_list", "run_report", "finish"),
        writes=("top20_at_risk.csv", "call_list.csv", "campaign_sizes.csv", "onboarding_list.csv", "run_report.md"),
        db_writes=("batch_runs",),
        next_stage=None,
    ),
)

STAGE_NAMES: tuple[str, ...] = tuple(s.name for s in STAGES)


def get_stage(ref: int | str) -> StageSpec:
    """Accept 3, "3", "stage3" or "stage3-feature_engineering"."""
    text = str(ref).strip()
    for spec in STAGES:
        if text in (str(spec.number), spec.short, spec.name):
            return spec
    raise KeyError(f"unknown stage {ref!r}; use a number 0-8, stageN or the full name such as stage1-data_cleaning")


def stages_for(kind: str) -> tuple[StageSpec, ...]:
    if kind not in RUN_KINDS:
        raise KeyError(f"unknown run kind {kind!r}; one of {sorted(RUN_KINDS)}")
    return tuple(STAGES[n] for n in RUN_KINDS[kind])


def all_step_names() -> set[str]:
    return {step for spec in STAGES for step in spec.steps} | set(NO_STAGE_STEPS)


# Stages that run in two kinds execute a subset of their steps (STAGE_PIPELINE_PLAN.md 6.2, 5.7, 5.8).
KIND_STEPS: dict[tuple[str, str], tuple[str, ...]] = {
    ("stage7-monitoring", "scoring"): ("drift_data", "drift_schema", "drift_prediction", "alert"),
    ("stage7-monitoring", "labels"): ("land_outcomes", "validate_outcomes", "labels", "performance", "alert"),
    ("stage8-reporting", "labels"): ("run_report", "finish"),
}


def steps_for(spec: StageSpec, kind: str) -> tuple[str, ...]:
    """The steps a stage runs in a run kind (the pane's checklist)."""
    return KIND_STEPS.get((spec.name, kind), spec.steps)
