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
    assert t["decision_threshold"] == pytest.approx(0.25968611240386963, abs=TOL)
    assert t["method"] == "recall_target_and_precision_floor"
    assert t["medium_floor"] == pytest.approx(0.10968611240386963, abs=TOL)
    assert t["recall_at_threshold"] == 0.8823529411764706
    assert t["criteria"] == {"recall_target": 0.8, "precision_floor": 0.6}
    curve = pd.read_csv(folder / "threshold_curve.csv")
    at = curve.loc[(curve["threshold"] - t["decision_threshold"]).abs().idxmin()]
    assert (at["flagged"], at["cost_150_15"], at["cost_5_1"]) == (75, 1350, 60)
    p = json.loads((folder / "params.json").read_text())
    assert p["source"] == "frozen" and p["params"]["max_depth"] == 7
    assert p["params"]["scale_pos_weight"] == pytest.approx(5.182978723404255, abs=TOL)


def test_val_metrics(stage4):
    m = json.loads((stage4[0] / "train_val_metrics.json").read_text())
    assert m["train_auc"] == pytest.approx(0.9990077909373581, abs=1e-10)
    v = m["val"]
    assert v["auc_roc"] == pytest.approx(0.9355420329051161, abs=1e-10)
    assert (v["recall"], v["precision"]) == (pytest.approx(0.8823529411764706), pytest.approx(0.6))
    assert v["pr_auc"] == pytest.approx(0.7980414745875145, abs=1e-10)
    assert v["brier_score"] == pytest.approx(0.0675040136981669, abs=1e-10)
    assert (v["true_positives"], v["false_positives"], v["false_negatives"], v["true_negatives"]) == (45, 30, 6, 231)
    assert (v["flagged"], v["cost_eur"], v["business_cost_score"]) == (75, 1350, 60)
    s = m["val_scoreable"]
    assert (s["n_samples"], s["n_churned"], s["flagged"]) == (263, 25, 35)
    assert s["auc_roc"] == pytest.approx(0.914453781512605, abs=1e-10) and s["recall"] == pytest.approx(0.76)
    assert s["precision"] == pytest.approx(0.5428571428571428, abs=1e-12)


def test_shap_reference_predictions(stage4):
    folder, _ = stage4
    top = json.loads((folder / "shap_summary.json").read_text())["top"][:3]
    assert [(t["feature"], round(t["mean_abs_shap"], 3)) for t in top] == [
        ("tenure_months", 0.897),
        ("complain_risk", 0.521),
        ("address_per_tenure_ratio", 0.485),
    ]
    ref = json.loads((folder / "reference_profile.json").read_text())
    assert "__score__" in ref["columns"] and ref["n_rows"] == 1453
    score = ref["columns"]["__score__"]
    assert score["n"] == 263 and score["flagged_share"] == pytest.approx(0.13307984790874525, abs=1e-15)
    assert score["mean_probability"] == pytest.approx(0.13002032041549683, abs=1e-12)
    assert all(min(c["shares"]) > 0 for c in ref["columns"].values() if c["kind"] == "numeric")
    preds = pd.read_parquet(folder / "val_predictions.parquet")
    assert list(preds.columns) == ["customer_id", "churn", "probability", "flagged", "scoreable"]
    assert len(preds) == 312 and int(preds["scoreable"].sum()) == 263


def test_manifest_mlflow_off_and_version(stage4):
    folder, text = stage4
    m = read_manifest(folder / "manifest.json")
    assert m["model_version"] == "v2.0.0" and m["status"] == "completed"
    assert json.loads((folder / "mlflow_run.json").read_text())["status"] == "skipped"
    assert next(s for s in m["steps"] if s["name"] == "mlflow_log")["status"] == "skipped"
    assert (folder / "model.ubj").stat().st_size > 10_000
