import numpy as np
import pandas as pd
import pytest

from churnguard.stages.stage2_eda.categorical import categorical_test
from churnguard.stages.stage2_eda.class_balance import class_balance
from churnguard.stages.stage2_eda.narrator import band, numeric_sentence, p_verdict
from churnguard.stages.stage2_eda.numeric import numeric_test

D_BANDS, V_BANDS = [0.2, 0.5, 0.8], [0.1, 0.3]


def test_bands_and_verdicts():
    assert [band(x, D_BANDS, ["negligible", "small", "medium", "large"]) for x in (-0.1, 0.3, -0.6, 1.2)] == [
        "negligible",
        "small",
        "medium",
        "large",
    ]
    assert [band(x, V_BANDS, ["weak", "moderate", "strong"]) for x in (0.05, 0.2, 0.31)] == [
        "weak",
        "moderate",
        "strong",
    ]
    assert [p_verdict(p) for p in (1e-5, 0.005, 0.03, 0.2)] == [
        "highly significant",
        "very significant",
        "significant",
        "not significant",
    ]
    sentence = numeric_sentence("tenure_months", -1.0095, 1e-46, "large")
    assert "tenure_months" in sentence and "\u2014" not in sentence


def test_class_balance_severity():
    y = pd.Series([0] * 1218 + [1] * 235)
    cb = class_balance(y, [2.0, 5.0, 10.0])
    assert (cb["rows"], cb["churned"], cb["retained"]) == (1453, 235, 1218)
    assert cb["churn_rate"] == pytest.approx(0.16173434273916035, abs=1e-15)
    assert cb["imbalance_ratio"] == pytest.approx(5.182978723404255, abs=1e-12)
    assert (cb["severity"], cb["strategy"]) == ("heavy", "weights_plus_threshold_tuning")
    assert class_balance(pd.Series([0] * 5 + [1]), [2.0, 5.0, 10.0])["severity"] == "heavy"  # 5:1 is the edge
    assert class_balance(pd.Series([0] * 3 + [1]), [2.0, 5.0, 10.0])["severity"] == "moderate"


def test_numeric_test_matches_scipy():
    from scipy.stats import mannwhitneyu

    rng = np.random.default_rng(0)
    x = pd.Series(np.r_[rng.normal(10, 2, 200), [np.nan] * 5, rng.normal(8, 2, 50)])
    y = pd.Series([0] * 205 + [1] * 50)
    r = numeric_test(x, y, alpha=0.05, d_bands=D_BANDS, skew_heavy=1.5, skew_moderate=0.8, outlier_pct=5.0)
    churned, retained = x[y == 1].dropna(), x[y == 0].dropna()
    pooled = np.sqrt(
        ((len(churned) - 1) * churned.var() + (len(retained) - 1) * retained.var()) / (len(churned) + len(retained) - 2)
    )
    assert r["n"] == 250 and r["cohens_d"] == pytest.approx((churned.mean() - retained.mean()) / pooled)
    assert r["p_value"] == mannwhitneyu(churned, retained, alternative="two-sided").pvalue
    assert list(r)[:17] == [  # design 5.2 numeric_tests.csv order (feature is added by the stage)
        "n",
        "n_missing",
        "mean_churn",
        "mean_stay",
        "median",
        "std",
        "skewness",
        "kurtosis",
        "mann_whitney_u",
        "p_value",
        "cohens_d",
        "d_band",
        "iqr_low",
        "iqr_high",
        "outlier_pct",
        "transform_suggestion",
        "narrative",
    ]
    kept = x.dropna()
    q1, q3 = kept.quantile(0.25), kept.quantile(0.75)
    assert (r["n_missing"], r["median"], r["std"], r["kurtosis"]) == (5, kept.median(), kept.std(), kept.kurt())
    assert (r["iqr_low"], r["iqr_high"]) == (q1 - 1.5 * (q3 - q1), q3 + 1.5 * (q3 - q1))


def test_categorical_test_uses_yates_on_2x2():
    from scipy.stats import chi2_contingency

    x = pd.Series(["a"] * 60 + ["b"] * 40)
    y = pd.Series([1] * 20 + [0] * 40 + [1] * 5 + [0] * 35)
    r = categorical_test(x, y, alpha=0.05, v_bands=V_BANDS, hotspot_lift=1.5, min_expected=5)
    chi2 = chi2_contingency(pd.crosstab(x, y))[0]
    assert r["chi2"] == chi2 and r["cramers_v"] == pytest.approx(np.sqrt(chi2 / 100))
    expected = chi2_contingency(pd.crosstab(x, y))[3]
    assert (r["n_levels"], r["min_expected"], r["v_band"]) == (2, float(expected.min()), "moderate")
    assert r["hotspot_levels"] == "" and list(r["levels"][0])[:6] == [
        "level",
        "count",
        "churned",
        "churn_rate",
        "lift",
        "hotspot",
    ]
    assert [lv["level"] for lv in r["levels"]] == ["a", "b"]
    assert r["levels"][0]["churn_rate"] == pytest.approx(1 / 3)
