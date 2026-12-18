import io
import json

import pandas as pd
import pytest

from churnguard.core.manifest import read_manifest
from churnguard.core.paths import Paths
from churnguard.core.runner import RunOptions, run_training

pytestmark = [pytest.mark.db, pytest.mark.data]
TOL = 1e-10


@pytest.fixture(scope="module")
def stage5(training_run_factory):
    result, text = training_run_factory(5)
    return result, result.run_dir / "stage5-evaluation_registry", text


def test_test_metrics_once(stage5):
    result, folder, _ = stage5
    t = json.loads((folder / "test_metrics.json").read_text())["test"]
    assert t["auc_roc"] == pytest.approx(0.871021021021021, abs=TOL)
    assert (t["recall"], t["precision"]) == (pytest.approx(25 / 36), pytest.approx(0.5, abs=1e-12))
    assert t["pr_auc"] == pytest.approx(0.6870391159692866, abs=TOL)
    assert t["brier_score"] == pytest.approx(0.10331302846336791, abs=TOL)
    assert (t["true_positives"], t["false_positives"], t["false_negatives"], t["true_negatives"]) == (25, 25, 11, 160)
    assert (t["flagged"], t["cost_eur"], t["business_cost_score"]) == (50, 2025, 80)
    s = json.loads((folder / "test_metrics.json").read_text())["test_scoreable"]
    assert (s["n_samples"], s["n_churned"], s["flagged"]) == (159, 12, 14)
    assert (s["recall"], s["precision"]) == (pytest.approx(3 / 12), pytest.approx(3 / 14))
    assert s["auc_roc"] == pytest.approx(0.7868480725623582, abs=TOL)
    cost = pd.read_csv(folder / "cost_report.csv", dtype={"weights": str}).set_index(["split", "subset", "weights"])
    assert cost.loc[("test", "all", "150/15"), ["model_cost", "nobody_churns_cost"]].tolist() == [2025, 5400]
    metrics = json.loads((folder / "test_metrics.json").read_text())
    floors = metrics["floors_on_test"]
    assert floors["precision"]["met"] is False and floors["precision"]["diff"] == pytest.approx(0.6 - 0.5)
    assert floors["recall"]["met"] is False and floors["confusion"] == {"tp": 25, "fp": 25, "fn": 11, "tn": 160}
    legacy = metrics["legacy_test_gates"]
    assert legacy["passed"] is False and legacy["confusion"] == floors["confusion"]
    preds = pd.read_parquet(folder / "test_predictions.parquet")
    assert list(preds.columns) == ["customer_id", "churn", "probability", "tenure_months", "scoreable", "flagged"]


def test_fairness(stage5):
    f = pd.read_csv(stage5[1] / "fairness.csv").set_index("level")
    expected = {
        "Female": (83, 0.5833, 0.3889),
        "Male": (138, 0.75, 0.5625),
        "Divorced": (64, 0.5556, 0.3333),
        "Married": (88, 0.5, 0.3636),
        "Single": (69, 0.8421, 0.6667),
    }
    for level, (n, recall, precision) in expected.items():
        assert f.loc[level, "n"] == n
        assert round(f.loc[level, "recall"], 4) == recall and round(f.loc[level, "precision"], 4) == precision


def test_registered_as_staging_with_a_warn(stage5, training_run_factory):
    result, folder, text = stage5
    m = read_manifest(folder / "manifest.json")
    assert (result.exit_code, m["level"]) == (0, "warn")
    assert m["warnings"][0].startswith("train-val AUC gap 0.086")
    gates = json.loads((folder / "gate_results.json").read_text())
    assert gates["passed"] is True
    assert json.loads((folder / "golden_check.json").read_text())["status"] in ("match", "no_golden")
    final = result.run_dir.parents[1] / "models" / "registry" / "v3.0.1"
    # state at registration time: the shared test DB row is promoted later by promoted_model (tests/api etc.)
    registered = training_run_factory.registrations[result.model_version_id]
    row, events = registered["row"], registered["registry_events"]
    assert row[:3] == ("staging", True, "models/registry/v3.0.1/") and row[4] == pytest.approx(0.38017091155052185)
    assert events >= 1
    if final.exists():  # the first stage-5 run of the session copied the files
        files = json.loads((final / "manifest.json").read_text())["files"]
        assert files["feature_bundle.json"]["produced_by"] == "stage3-feature_engineering"
        assert sorted(p.name for p in final.iterdir()) == sorted(
            [
                "model.ubj",
                "feature_bundle.json",
                "reference_profile.json",
                "thresholds.json",
                "metrics.json",
                "shap_summary.json",
                "manifest.json",
            ]
        )
    assert "  status  WARN" in text and "model_versions" in text
    card = (folder / "model_card.md").read_text()
    for text in (
        "0 exact pairs remain",
        "Small test split: 221 rows, 36 churners: one churner moves recall by 0.03",
        "Test precision 0.500 is below the 0.60 floor met on validation",
        "Test recall 0.694 is below the 0.80 target met on validation",
        "Tenure-0 customers hold 137 of the 238 churners and are never scored",
        "Constant on this dataset: order_value_declining_flag. Kept so the feature set matches v1",
        "Unseen levels of a target-encoded column fall back to that column's own train churn rate",
        "Target encoding is not smoothed: each level gets its raw train churn rate",
        "## Parameter selection",
        "| tuned | 0.9005 | 0.7778 (28/36) | 0.6087 | 0.3616 |",
        "| v1 (chosen) | 0.9113 | 0.8056 (29/36) | 0.6042 | 0.3802 |",
        "best mean CV recall of 0.462",
        "the margin is 1 churner",
        "The v1 params come from an Optuna search on the leaky 5,630-row v1 data",
        "validation metrics are optimistic; the test split is the only unbiased figure",
        "computed in a separate throwaway test database (insert-only) and never read or used",
        "reproduced the tuned row above exactly; its trials are in runs/20261218-161419_training_0909e34e/",
        "read by 1 distinct model in stage 5",
        "1 kept pair is equal on all 10 numerics: 50004/51367 (train/train, churn 1/1, differ in preferred_order_cat)",
        "The duplicate rule matches on churn (one of its 7 categoricals): the label helps decide what is a duplicate",
        "passthrough city_tier is still standard scaled",
    ):
        assert text in card, text
    assert (
        "10 near pairs remain among the kept rows (4 across splits: 1 train-val, 2 train-test, 1 val-test; "
        "0 of them exact)" in card
    )


def test_a_second_run_reports_the_same_model(stage5, settings):
    out = io.StringIO()
    work = stage5[0].run_dir.parents[1]  # the registry copy lives in the first run's work folder
    result = run_training(RunOptions(database="test", mlflow=False), settings=settings, paths=Paths(work=work), out=out)
    assert result.exit_code == 0
    assert "same sha256 as registered v3.0.1; 7 registry files and row verified" in out.getvalue()
    from churnguard.core.db import connect

    with connect(settings, "app", settings.test_db) as conn:
        run_dir = conn.execute(
            "SELECT b.run_dir FROM model_versions m JOIN batch_runs b ON b.batch_run_id = m.trained_by_run_id "
            "WHERE m.version = 'v3.0.1'"
        ).fetchone()[0]
    metrics = json.loads((result.run_dir / "stage5-evaluation_registry" / "metrics.json").read_text())
    assert metrics["version"] == "v3.0.1" and metrics["test"]["auc_roc"] == pytest.approx(0.871021021021021)
    card = (result.run_dir / "stage5-evaluation_registry" / "model_card.md").read_text()
    assert f"- Trained by run: {run_dir.split('/')[1]}" in card and result.run_id not in card
    first = json.loads((stage5[1] / "test_metrics.json").read_text())["test_looks"]
    looks = json.loads((result.run_dir / "stage5-evaluation_registry" / "test_metrics.json").read_text())["test_looks"]
    assert first >= 1 and looks == first and f"read by {looks} " in card  # same frozen model: no new look


def test_a_rerun_fails_when_the_registered_row_differs(stage5, settings):
    from churnguard.core.db import connect

    sql = "UPDATE model_versions SET medium_floor = %s WHERE version = 'v3.0.1'"
    with connect(settings, "app", settings.test_db, autocommit=True) as conn:
        floor = conn.execute("SELECT medium_floor FROM model_versions WHERE version = 'v3.0.1'").fetchone()[0]
        conn.execute(sql, (floor + 1e-9,))
    try:
        out = io.StringIO()
        work = stage5[0].run_dir.parents[1]
        result = run_training(
            RunOptions(database="test", mlflow=False), settings=settings, paths=Paths(work=work), out=out
        )
    finally:
        with connect(settings, "app", settings.test_db, autocommit=True) as conn:
            conn.execute(sql, (floor,))
    assert (result.status, result.failed_stage) == ("failed", "stage5-evaluation_registry")
    assert "medium_floor" in out.getvalue()


def test_a_tuned_run_registers_the_next_minor(stage5, settings, tmp_path):
    overrides = {
        "stage4-training": {
            "tune": {"n_trials": 2, "n_folds": 2},
            "hyperparameters": {"random_state": 7, "eval_metric": "auc"},  # the tune path reads both from config
        }
    }
    result = run_training(
        RunOptions(tune=True, database="test", mlflow=False, config_overrides=overrides),
        settings=settings,
        paths=Paths(work=tmp_path),
        out=io.StringIO(),
    )
    assert result.exit_code in (0, 2)  # 2 when the 2-trial model misses a gate (registered as rejected)
    m = read_manifest(result.run_dir / "stage4-training" / "manifest.json")
    assert m["model_version"] == "v3.1.0"
    first = json.loads((stage5[1] / "test_metrics.json").read_text())["test_looks"]
    tuned = json.loads((result.run_dir / "stage5-evaluation_registry" / "test_metrics.json").read_text())
    assert tuned["test_looks"] == first + 1  # a new model is a new look
    params = json.loads((result.run_dir / "stage4-training" / "params.json").read_text())["params"]
    assert (params["random_state"], params["eval_metric"]) == (7, "auc")
    trials = pd.read_csv(result.run_dir / "stage4-training" / "optuna_trials.csv")
    assert list(trials.columns) == ["trial", "params", "mean_cv_recall", "folds_below_floor", "state"]
    assert len(trials) == 2
    from churnguard.core.db import connect

    with connect(settings, "app", settings.test_db) as conn:
        stage = conn.execute("SELECT stage::text FROM model_versions WHERE version = 'v3.1.0'").fetchone()[0]
    assert stage == ("staging" if result.exit_code == 0 else "rejected")
