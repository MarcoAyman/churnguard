import numpy as np
import pandas as pd
import pytest

from churnguard.stages.stage2_eda.cohorts import cohort_table
from churnguard.stages.stage2_eda.correlation import correlation_vif
from churnguard.stages.stage2_eda.drops import drop_candidates


def test_correlation_is_listwise_and_vif_is_the_inverse_diagonal():
    rng = np.random.default_rng(1)
    a = rng.normal(size=300)
    df = pd.DataFrame({"a": a, "b": a * 0.9 + rng.normal(scale=0.3, size=300), "c": rng.normal(size=300)})
    df.loc[:9, "c"] = np.nan
    r = correlation_vif(df, ["a", "b", "c"], moderate=0.5, strong=0.85)
    assert r["sample_size"] == 290
    corr = df.dropna().corr()
    assert r["matrix"].equals(corr)
    assert r["vif"]["a"] == pytest.approx(np.linalg.inv(corr.values)[0, 0])
    assert [(p["feature_a"], p["feature_b"], p["severity"]) for p in r["pairs"]] == [("a", "b", "strong")]


def test_cohorts_tenure_bins_and_tenure_zero():
    df = pd.DataFrame(
        {"tenure_months": [0, 0, 3, 10, 30, np.nan], "churn": [1, 1, 0, 0, 0, 1], "city_tier": [1, 1, 2, 2, 3, 3]}
    )
    spec = {
        "tenure": {"column": "tenure_months", "bins": [-0.1, 6, 24, 10000], "labels": ["0-6", "6-24", "24+"]},
        "city_tier": {"column": "city_tier"},
    }
    t = cohort_table(df, spec, hotspot_lift=2.0)
    assert list(t.columns) == ["cohort", "bucket", "count", "churned", "churn_rate", "lift", "hotspot"]
    tenure = t[t["cohort"] == "tenure"].set_index("bucket")
    assert tenure["count"].to_dict() == {"0-6": 3, "6-24": 1, "24+": 1}
    zero = t[t["cohort"] == "tenure_zero"].iloc[0]
    assert (zero["bucket"], zero["count"], zero["churn_rate"]) == ("0", 2, 1.0)
    assert bool(zero["hotspot"]) is True  # lift 1.0 / 0.5 = 2.0


def test_drop_candidates_written_rule():
    numeric = pd.DataFrame({"feature": ["x", "y", "z"], "p_value": [0.3, 0.3, 0.01], "cohens_d": [0.1, 0.4, 0.1]})
    categorical = pd.DataFrame({"feature": ["g", "h"], "p_value": [0.33, 0.01], "cramers_v": [0.02, 0.05]})
    d = drop_candidates(numeric, categorical, alpha=0.05, d_small=0.2, v_weak=0.1)
    assert d["feature"].tolist() == ["x", "g"]
    assert list(d.columns) == ["feature", "reasons", "rule", "kind", "p_value", "effect_size"]
    assert d["reasons"].tolist() == ["p 0.3 >= 0.05 and |d| 0.100 < 0.2", "p 0.33 >= 0.05 and V 0.020 < 0.1"]


def test_drop_candidates_also_flag_strong_pairs_high_vif_and_zero_variance():
    numeric = pd.DataFrame({"feature": ["x", "y", "z"], "p_value": [0.3, 0.01, 0.01], "cohens_d": [0.1, 0.4, 0.5]})
    categorical = pd.DataFrame({"feature": ["g"], "p_value": [0.01], "cramers_v": [0.3]})
    d = drop_candidates(
        numeric,
        categorical,
        alpha=0.05,
        d_small=0.2,
        v_weak=0.1,
        pairs=[{"feature_a": "x", "feature_b": "y", "pearson_r": 0.9}],
        corr_strong=0.85,
        vif={"x": 1.0, "y": 12.0, "z": 1.0},
        vif_limit=10,
        variances={"x": 1.0, "y": 1.0, "z": 0.0},
    ).set_index("feature")
    assert d.index.tolist() == ["x", "y", "z"]
    assert d.loc["x", "reasons"] == "p 0.3 >= 0.05 and |d| 0.100 < 0.2; |r| 0.900 >= 0.85 with y"
    assert d.loc["y", "rule"] == "|r| >= 0.85; VIF > 10" and d.loc["z", "reasons"] == "variance 0 on train"
