import hashlib
import io
import json

import numpy as np
import pandas as pd
import pytest

from churnguard.core.config import load_model_config
from churnguard.core.paths import REPO_ROOT, Paths
from churnguard.core.runner import run_golden
from churnguard.stages.stage2_eda.categorical import categorical_test
from churnguard.stages.stage2_eda.class_balance import class_balance
from churnguard.stages.stage2_eda.cohorts import cohort_table
from churnguard.stages.stage2_eda.correlation import correlation_vif
from churnguard.stages.stage2_eda.numeric import numeric_test
from churnguard.stages.stage3_feature_engineering.imputer import RawImputer

pytestmark = [pytest.mark.golden, pytest.mark.db, pytest.mark.data]
GOLDEN = REPO_ROOT / "tests" / "golden" / "v1.0.0"


@pytest.fixture(scope="module")
def golden_run(settings, tmp_path_factory):
    out = io.StringIO()
    result = run_golden("v1.0.0", settings=settings, paths=Paths(work=tmp_path_factory.mktemp("golden")), out=out)
    return result, out.getvalue()


def test_v1_metrics_bit_for_bit(golden_run):
    result, text = golden_run
    assert result.exit_code == 0, text
    run = result.run_dir
    check = json.loads((run / "stage5-evaluation_registry/golden_check.json").read_text())
    assert (check["status"], check["compared"], len(check["rows"])) == ("match", 29, 29)
    assert all(r["actual"] == r["expected"] and r["diff"] == 0 for r in check["rows"])  # bit for bit, no tolerance
    t = json.loads((run / "stage4-training/thresholds.json").read_text())["decision_threshold"]
    assert t == 0.20968244969844818
    tv = json.loads((run / "stage4-training/train_val_metrics.json").read_text())
    assert tv["train_auc"] == 0.9989780550774527
    assert tv["val"]["cost_eur"] == 1965
    test = json.loads((run / "stage5-evaluation_registry/test_metrics.json").read_text())["test"]
    assert test["cost_eur"] == 1575 and test["auc_roc"] == 0.9901027788351732
    s1 = json.loads((run / "stage1-data_cleaning/manifest.json").read_text())["metrics"]
    assert (s1["train_rows"], s1["val_rows"], s1["test_rows"]) == (3940, 845, 845)


def test_v1_features_and_shap(golden_run):
    run = golden_run[0].run_dir
    fitted = json.loads((run / "stage3-feature_engineering/fitted_transforms.json").read_text())
    assert fitted["imputer"]["medians"] == {
        "tenure_months": 9.0,
        "warehouse_to_home": 14.0,
        "hour_spend_on_app": 3.0,
        "order_amount_hike_from_last_year": 15.0,
        "order_count": 2.0,
        "day_since_last_order": 3.0,
    }
    assert fitted["complain_rates"] == {"0": 0.11224849982350865, "1": 0.31255645889792233}
    assert (fitted["warehouse_log_median"], fitted["address_iqr_cap"]) == (2.70805020110221, 12.0)
    names = json.loads((GOLDEN / "feature_names.json").read_text())["feature_names"]
    train = pd.read_parquet(run / "stage3-feature_engineering/model_inputs_train.parquet")
    assert hashlib.sha256(train[names].to_numpy("float64").tobytes()).hexdigest()[:16] == "85236f63b25a6bf4"
    top = json.loads((run / "stage4-training/shap_summary.json").read_text())["top"][:3]
    assert [(x["feature"], round(x["mean_abs_shap"], 3)) for x in top] == [
        ("tenure_months", 0.903),
        ("address_per_tenure_ratio", 0.717),
        ("complain_risk", 0.482),
    ]


def test_v1_eda_on_all_rows(golden_run):
    """v1 ran EDA on all 5,630 rows after full-file median imputation (AGENTIC/cleaning/cleaner.py:64-76)."""
    cfg = load_model_config()
    s2, s3 = cfg.section("stage2-eda"), cfg.section("stage3-feature_engineering")
    clean = pd.read_parquet(golden_run[0].run_dir / "stage1-data_cleaning/clean.parquet")
    df = RawImputer.fit(clean, s3["impute_median"], s3["impute_zero"]).transform(clean)
    want = json.loads((GOLDEN / "eda_all_rows.json").read_text())
    cb = class_balance(df["churn"], s2["imbalance_bands"])
    assert cb["churn_rate"] == pytest.approx(want["class_balance"]["churn_rate"], abs=1e-12)
    assert cb["severity"] == want["class_balance"]["severity"]
    for f, w in want["categorical"].items():
        r = categorical_test(df[f], df["churn"], alpha=0.05, v_bands=s2["v_bands"], hotspot_lift=1.5, min_expected=5)
        assert r["cramers_v"] == pytest.approx(w["cramers_v"], abs=1e-9)
        assert r["p_value"] == pytest.approx(w["p_value"], rel=1e-9)
    for f, w in want["numeric"].items():
        r = numeric_test(
            df[f], df["churn"], alpha=0.05, d_bands=s2["d_bands"], skew_heavy=1.5, skew_moderate=0.8, outlier_pct=5.0
        )
        assert r["cohens_d"] == pytest.approx(w["cohens_d"], abs=1e-9)
        assert r["p_value"] == pytest.approx(w["p_value"], rel=1e-9)
    corr = correlation_vif(df, s2["numeric"], moderate=0.5, strong=0.85)
    assert corr["sample_size"] == 5630
    for f, v in want["vif"].items():
        assert corr["vif"][f] == pytest.approx(v, abs=1e-9)
    tenure = cohort_table(df, {"tenure": s2["cohorts"]["tenure"]}, hotspot_lift=2.0)
    got = tenure[tenure["cohort"] == "tenure"].set_index("bucket")
    for level, w in want["cohorts_tenure"].items():
        assert got.loc[level, "count"] == w["count"]
        assert got.loc[level, "churn_rate"] == pytest.approx(w["churn_rate"], abs=1e-12)
    assert np.isclose(round(corr["pairs"][0]["pearson_r"], 4), 0.6155)
