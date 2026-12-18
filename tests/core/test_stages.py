import re
from pathlib import Path

import pytest

from churnguard.core.stages import (
    NO_STAGE_STEPS,
    RUN_KINDS,
    STAGE_NAMES,
    STAGES,
    all_step_names,
    get_stage,
    stages_for,
)

# The fixed step list of every stage, pinned verbatim.
EXPECTED_STEPS = {
    "stage0-ingest": ["check_file", "sha256", "read_sheet", "profile", "write"],
    "stage1-data_cleaning": [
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
    ],
    "stage2-eda": [
        "sanity",
        "class_balance",
        "numeric_tests",
        "categorical_tests",
        "correlation_vif",
        "cohorts",
        "drop_candidates",
        "publish",
    ],
    "stage3-feature_engineering": [
        "decide",
        "impute_fit",
        "engineer_fit",
        "transform",
        "preprocess_fit",
        "check_inputs",
        "test_features",
        "save_bundle",
        "publish",
    ],
    "stage4-training": [
        "scale_pos_weight",
        "hyperparameters",
        "fit",
        "predict",
        "threshold",
        "threshold_curve",
        "medium_floor",
        "val_metrics",
        "shap_global",
        "reference_scores",
        "reference_profile",
        "mlflow_log",
    ],
    "stage5-evaluation_registry": [
        "gates",
        "test_once",
        "cost",
        "fairness",
        "golden_check",
        "registry_copy",
        "register",
        "model_card",
        "finish",
    ],
    "stage6-batch_scoring": ["land", "validate", "quarantine", "load", "select_model", "eligibility", "score", "write"],
    "stage7-monitoring": [
        "drift_data",
        "drift_schema",
        "drift_prediction",
        "alert",
        "land_outcomes",
        "validate_outcomes",
        "labels",
        "performance",
    ],
    "stage8-reporting": ["top20", "offers", "call_list", "campaign_sizes", "onboarding_list", "run_report", "finish"],
}


def test_nine_stages_in_order():
    assert [s.number for s in STAGES] == list(range(9))
    assert STAGE_NAMES == tuple(EXPECTED_STEPS)


def test_names_follow_the_folder_rule():
    for s in STAGES:
        assert re.fullmatch(r"stage\d-[a-z_]+", s.name)
        assert s.package == s.name.replace("-", "_")
        assert s.short == f"stage{s.number}"


def test_step_vocabulary_matches_the_design():
    assert {s.name: list(s.steps) for s in STAGES} == EXPECTED_STEPS
    assert NO_STAGE_STEPS == ("reap", "registry")


def test_next_stage_chain():
    assert [s.next_stage for s in STAGES] == [*STAGE_NAMES[1:], None]


def test_get_stage_accepts_every_spelling():
    for ref in (3, "3", "stage3", "stage3-feature_engineering"):
        assert get_stage(ref).name == "stage3-feature_engineering"
    for bad in ("stage9", "feature_engineering", 12):
        with pytest.raises(KeyError):
            get_stage(bad)


def test_run_kinds():
    assert [s.number for s in stages_for("training")] == [0, 1, 2, 3, 4, 5]
    assert [s.number for s in stages_for("scoring")] == [6, 7, 8]
    assert [s.number for s in stages_for("labels")] == [7, 8]
    for kind, numbers in RUN_KINDS.items():
        assert all(kind in STAGES[n].run_kinds for n in numbers)
    with pytest.raises(KeyError):
        stages_for("nightly")


def test_all_step_names_includes_the_no_stage_steps():
    names = all_step_names()
    assert {"reap", "registry", "dedupe_families", "mlflow_log"} <= names


def test_every_stage_package_on_disk_is_a_known_stage():
    stages_dir = Path(__file__).resolve().parents[2] / "src" / "churnguard" / "stages"
    known = {s.package for s in STAGES}
    for folder in stages_dir.iterdir():
        if folder.is_dir() and folder.name.startswith("stage"):
            assert folder.name in known
