import json

import pandas as pd
import pytest

from churnguard.core.manifest import read_manifest

pytestmark = [pytest.mark.db, pytest.mark.data]
TOL = 1e-12


@pytest.fixture(scope="module")
def stage4(training_run_factory):
    result, text = training_run_factory(4)
    return result.run_dir / "stage4-training", text


def test_threshold_and_params(stage4):
    folder, _ = stage4
    t = json.loads((folder / "thresholds.json").read_text())
    assert t["decision_threshold"] == pytest.approx(0.38017091155052185, abs=TOL)
    assert t["method"] == "recall_target_and_precision_floor"
    assert t["medium_floor"] == pytest.approx(0.23017091155052186, abs=TOL)
    assert t["recall_at_threshold"] == 29 / 36
    assert t["criteria"] == {"recall_target": 0.8, "precision_floor": 0.6}
    curve = pd.read_csv(folder / "threshold_curve.csv")
    at = curve.loc[(curve["threshold"] - t["decision_threshold"]).abs().idxmin()]
    assert (at["flagged"], at["cost_150_15"], at["cost_5_1"]) == (48, 1335, 54)
    p = json.loads((folder / "params.json").read_text())
    assert p["source"] == "frozen" and p["params"]["max_depth"] == 7
    assert p["params"]["scale_pos_weight"] == pytest.approx(5.198795180722891, abs=TOL)


def test_val_metrics(stage4):
    m = json.loads((stage4[0] / "train_val_metrics.json").read_text())
    assert m["train_auc"] == pytest.approx(0.9973544234876935, abs=1e-10)
    v = m["val"]
    assert v["auc_roc"] == pytest.approx(0.9112612612612613, abs=1e-10)
    assert (v["recall"], v["precision"]) == (pytest.approx(29 / 36), pytest.approx(29 / 48))
    assert v["pr_auc"] == pytest.approx(0.7861319930689893, abs=1e-10)
    assert v["brier_score"] == pytest.approx(0.07913286941691187, abs=1e-10)
    assert (v["true_positives"], v["false_positives"], v["false_negatives"], v["true_negatives"]) == (29, 19, 7, 166)
    assert (v["flagged"], v["cost_eur"], v["business_cost_score"]) == (48, 1335, 54)
    s = m["val_scoreable"]
    assert (s["n_samples"], s["n_churned"], s["flagged"]) == (151, 7, 4)
    assert s["auc_roc"] == pytest.approx(0.7291666666666666, abs=1e-10) and s["recall"] == pytest.approx(2 / 7)
    assert s["precision"] == pytest.approx(2 / 4, abs=1e-12)


def test_shap_reference_predictions(stage4):
    folder, _ = stage4
    top = json.loads((folder / "shap_summary.json").read_text())["top"][:3]
    assert [(t["feature"], round(t["mean_abs_shap"], 3)) for t in top] == [
        ("tenure_months", 0.887),
        ("complain_risk", 0.573),
        ("address_per_tenure_ratio", 0.52),
    ]
    ref = json.loads((folder / "reference_profile.json").read_text())
    # the feature reference: the 891 of 1,029 train customers with a tenure and an order count (live-file rows)
    assert "__score__" in ref["columns"] and ref["n_rows"] == 891
    assert ref["columns"]["tenure_months"]["null_share"] == ref["columns"]["order_count"]["null_share"] == 0.0
    score = ref["columns"]["__score__"]
    # the score reference: scoreable train customers out of fold plus scoreable val customers, all out of sample
    assert score["sources"] == {"train_out_of_fold": {"n": 702, "flagged": 37}, "val": {"n": 151, "flagged": 4}}
    assert (score["n"], score["flagged"]) == (853, 41) and score["flagged_share"] == pytest.approx(41 / 853, abs=1e-15)
    assert score["mean_probability"] == pytest.approx(0.08982135355472565, abs=1e-12)
    scores = pd.read_parquet(folder / "reference_scores.parquet")
    assert list(scores.columns) == ["customer_id", "source", "probability", "flagged"]
    assert len(scores) == 853 and scores["customer_id"].is_unique and int(scores["flagged"].sum()) == 41
    assert all(min(c["shares"]) > 0 for c in ref["columns"].values() if c["kind"] == "numeric")
    preds = pd.read_parquet(folder / "val_predictions.parquet")
    assert list(preds.columns) == ["customer_id", "churn", "probability", "flagged", "scoreable"]
    assert len(preds) == 221 and int(preds["scoreable"].sum()) == 151
    # the val part of the reference is the production model's own val scores
    val_part = scores[scores["source"] == "val"].set_index("customer_id")["probability"]
    assert val_part.to_dict() == preds[preds["scoreable"]].set_index("customer_id")["probability"].to_dict()


def test_manifest_mlflow_off_and_version(stage4):
    folder, text = stage4
    m = read_manifest(folder / "manifest.json")
    assert m["model_version"] == "v3.0.2" and m["status"] == "completed"
    assert json.loads((folder / "mlflow_run.json").read_text())["status"] == "skipped"
    assert next(s for s in m["steps"] if s["name"] == "mlflow_log")["status"] == "skipped"
    assert (folder / "model.ubj").stat().st_size > 10_000
