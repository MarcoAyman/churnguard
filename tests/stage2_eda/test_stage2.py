import json

import pandas as pd
import pytest

from churnguard.core.manifest import read_manifest

pytestmark = [pytest.mark.db, pytest.mark.data]
TOL = 1e-9
CAT = {  # feature: (cramers_v, p_value, chi2)
    "gender": (0.025287789783504024, 0.3350830441513344, 0.9291532695317052),
    "city_tier": (0.06653598820641764, 0.04010545542634512, 6.432485816756406),
    "marital_status": (0.17927706139927682, 7.232130635382267e-11, 46.69980467297398),
    "preferred_payment_mode": (0.09096285100017881, 0.01718494430695644, 12.022471100803301),
    "preferred_login_device": (0.04365383166158596, 0.09611100937436567, 2.7689196482264364),
    "preferred_order_cat": (0.20202212329904817, 4.067683475738467e-12, 59.30119935317771),
    "complain": (0.284078789637671, 2.5202602907448325e-27, 117.258202423072),
}
NUM = {  # feature: (cohens_d, p_value, skew, n, transform, signal)
    "tenure_months": (-1.0095135520311216, 1.0237272286344576e-46, 0.64303174895075, 1321, "none", "strong"),
    "order_count": (-0.05872350391086875, 0.3514013131554554, 2.2958394136186757, 1399, "log1p", "negligible"),
    "day_since_last_order": (-0.3999193620986318, 3.803746502187303e-12, 1.9020387304064534, 1409, "log1p", "weak"),
    "hour_spend_on_app": (0.09295710580415296, 0.267471320534718, 0.0898140715053474, 1321, "none", "negligible"),
    "number_of_address": (0.17241537180129693, 0.11153107905302743, 1.3600839067057093, 1453, "none", "negligible"),
    "number_of_device_registered": (
        0.3894232108967635,
        2.325028878260212e-07,
        -0.5231065213714702,
        1453,
        "none",
        "weak",
    ),
    "coupon_used": (-0.01205405456864122, 0.7645928263251884, 2.826081645028974, 1358, "log1p", "negligible"),
    "cashback_amount": (
        -0.4226436429950156,
        2.1985064406424313e-12,
        1.1773374568129926,
        1453,
        "log1p (optional)",
        "weak",
    ),
    "order_amount_hike_from_last_year": (
        -0.07059542759161125,
        0.12913733399929997,
        0.7842344393207729,
        1417,
        "none",
        "negligible",
    ),
    "warehouse_to_home": (0.1794738294504746, 0.023168285539172807, 2.1478192757170937, 1318, "log1p", "negligible"),
    "satisfaction_score": (0.20456347009376236, 0.004743068422963338, 0.030565698347662824, 1453, "none", "weak"),
}


@pytest.fixture(scope="module")
def stage2(training_run_factory):
    result, text = training_run_factory(2)
    return result, result.run_dir / "stage2-eda", text


def test_class_balance_and_manifest(stage2):
    result, folder, _ = stage2
    m = read_manifest(folder / "manifest.json")
    assert m["status"] == "completed" and m["metrics"]["rows"] == 1453
    cb = json.loads((folder / "class_balance.json").read_text())
    assert cb["churn_rate"] == pytest.approx(0.16173434273916035, abs=TOL)
    assert cb["imbalance_ratio"] == pytest.approx(5.182978723404255, abs=TOL) and cb["severity"] == "heavy"


def test_categorical_tests(stage2):
    cat = pd.read_csv(stage2[1] / "categorical_tests.csv").set_index("feature")
    assert list(cat.columns) == [
        *("n_levels", "chi2", "dof", "p_value", "min_expected", "cramers_v", "v_band", "hotspot_levels", "narrative"),
        *("n", "low_expected"),
    ]
    rates = pd.read_csv(stage2[1] / "category_churn_rates.csv")
    assert list(rates.columns) == ["feature", "level", "count", "churned", "churn_rate", "lift", "hotspot"]
    for feature, (v, p, chi2) in CAT.items():
        assert cat.loc[feature, "cramers_v"] == pytest.approx(v, abs=TOL)
        assert cat.loc[feature, "p_value"] == pytest.approx(p, rel=1e-9)
        assert cat.loc[feature, "chi2"] == pytest.approx(chi2, abs=1e-7)


def test_numeric_tests(stage2):
    num = pd.read_csv(stage2[1] / "numeric_tests.csv").set_index("feature")
    assert list(num.columns) == [
        *("n", "n_missing", "mean_churn", "mean_stay", "median", "std", "skewness", "kurtosis", "mann_whitney_u"),
        *("p_value", "cohens_d", "d_band", "iqr_low", "iqr_high", "outlier_pct", "transform_suggestion", "narrative"),
        "signal",
    ]
    assert (num.loc["tenure_months", "n_missing"], num.loc["tenure_months", "median"]) == (132, 8.0)
    for feature, (d, p, skew, n, transform, signal) in NUM.items():
        row = num.loc[feature]
        assert row["cohens_d"] == pytest.approx(d, abs=TOL) and row["p_value"] == pytest.approx(p, rel=1e-9)
        assert row["skewness"] == pytest.approx(skew, abs=TOL)
        assert (row["n"], row["transform_suggestion"], row["signal"]) == (n, transform, signal)


def test_correlation_cohorts_drops(stage2):
    folder = stage2[1]
    vif_csv = pd.read_csv(folder / "vif.csv")
    assert list(vif_csv.columns) == ["feature", "vif", "flag"] and not vif_csv["flag"].any()
    vif = vif_csv.set_index("feature")["vif"]
    assert vif.idxmax() == "order_count" and vif.max() == pytest.approx(2.535146216731291, abs=TOL)
    m = read_manifest(folder / "manifest.json")
    assert m["metrics"]["correlation_sample_size"] == 825
    assert m["metrics"]["strongest_pair_r"] == pytest.approx(0.7428, abs=5e-5)
    cohorts = pd.read_csv(folder / "cohorts.csv", dtype={"bucket": str})
    assert list(cohorts.columns) == ["cohort", "bucket", "count", "churned", "churn_rate", "lift", "hotspot"]
    tenure = cohorts[cohorts["cohort"] == "tenure"].set_index("bucket")
    assert tenure["count"].to_dict() == {"0-6": 556, "6-24": 667, "24+": 98}
    assert tenure.loc["0-6", "churn_rate"] == pytest.approx(0.2841726618705036, abs=TOL)
    zero = cohorts[cohorts["cohort"] == "tenure_zero"].iloc[0]
    assert (zero["count"], round(zero["churn_rate"], 12)) == (272, round(0.5183823529411765, 12))
    cod = cohorts[(cohorts["cohort"] == "preferred_payment_mode") & (cohorts["bucket"] == "COD")].iloc[0]
    assert (cod["count"], cod["churn_rate"]) == (128, 0.25)
    drops = pd.read_csv(folder / "drop_candidates.csv")
    assert list(drops.columns) == ["feature", "reasons", "rule", "kind", "p_value", "effect_size"]
    assert drops.loc[0, "reasons"] == "p 0.35 >= 0.05 and |d| 0.059 < 0.2"
    assert drops["feature"].tolist() == [
        "order_count",
        "hour_spend_on_app",
        "number_of_address",
        "coupon_used",
        "order_amount_hike_from_last_year",
        "gender",
        "preferred_login_device",
    ]


def test_feature_stats_rows(stage2, settings, test_db):
    from churnguard.core.db import connect

    with connect(settings, "app", test_db) as conn:
        rows = conn.execute(
            "SELECT feature, kind, computed_on, effect_size FROM feature_stats "
            "WHERE kind IN ('numeric', 'categorical') ORDER BY feature"
        ).fetchall()
    assert len(rows) == 18 and {r[2] for r in rows} == {"train"}
    complain = next(r for r in rows if r[0] == "complain")
    assert complain[1] == "categorical" and complain[3] == pytest.approx(0.284078789637671, abs=TOL)
