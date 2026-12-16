import json

import pandas as pd
import pytest

from churnguard.core.manifest import read_manifest

pytestmark = [pytest.mark.db, pytest.mark.data]
TOL = 1e-9
CAT = {  # feature: (cramers_v, p_value, chi2)
    "gender": (0.0198773785810115, 0.5237164219346051, 0.4065683744511913),
    "city_tier": (0.0650249803342241, 0.1135589003659137, 4.350867261422756),
    "marital_status": (0.1704840928113481, 3.2034960354547405e-07, 29.9077058528579),
    "preferred_payment_mode": (0.0947662518492292, 0.0553481127877032, 9.24108112174854),
    "preferred_login_device": (0.0574647474037482, 0.065277066842991, 3.397960912807716),
    "preferred_order_cat": (0.2222650927893802, 2.4173097610206416e-10, 50.83442284537932),
    "complain": (0.2227322264040108, 9.011979258261979e-13, 51.048324374575294),
}
NUM = {  # feature: (cohens_d, p_value, skew, n, transform, signal)
    "tenure_months": (-1.0330762218072966, 7.233505878069181e-34, 0.5940484511813134, 938, "none", "strong"),
    "order_count": (-0.13309670607876, 0.0459772346945576, 2.2856653897230834, 982, "log1p", "negligible"),
    "day_since_last_order": (-0.4862567393531689, 5.623763748875864e-11, 0.8808366729105908, 1005, "none", "weak"),
    "hour_spend_on_app": (0.0224631052281324, 0.896620418439644, 0.1145443268586456, 931, "none", "negligible"),
    "number_of_address": (0.077715059198374, 0.7115460431908722, 1.3929871102432418, 1029, "none", "negligible"),
    "number_of_device_registered": (0.2840231673386307, 0.0013883084610047, -0.5052378913514174, 1029, "none", "weak"),
    "coupon_used": (0.0519639780446387, 0.9962003567146552, 3.125039682003273, 963, "log1p", "negligible"),
    "cashback_amount": (
        -0.4586613527175959,
        3.05228960858251e-11,
        1.1169997140456398,
        1029,
        "log1p (optional)",
        "weak",
    ),
    "order_amount_hike_from_last_year": (
        2.386100354768188e-05,
        0.6899590524618551,
        0.7781651386354063,
        1007,
        "none",
        "negligible",
    ),
    "warehouse_to_home": (0.1532633185447359, 0.0207050515143238, 2.79677916659601, 935, "log1p", "negligible"),
    "satisfaction_score": (0.2772765976772695, 0.0016337879573198, -0.0356883045137527, 1029, "none", "weak"),
}


@pytest.fixture(scope="module")
def stage2(training_run_factory):
    result, text = training_run_factory(2)
    return result, result.run_dir / "stage2-eda", text


def test_class_balance_and_manifest(stage2):
    result, folder, _ = stage2
    m = read_manifest(folder / "manifest.json")
    assert m["status"] == "completed" and m["metrics"]["rows"] == 1029
    cb = json.loads((folder / "class_balance.json").read_text())
    assert cb["churn_rate"] == pytest.approx(0.16132167152575316, abs=TOL)
    assert cb["imbalance_ratio"] == pytest.approx(5.198795180722891, abs=TOL) and cb["severity"] == "heavy"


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
    assert (num.loc["tenure_months", "n_missing"], num.loc["tenure_months", "median"]) == (91, 8.0)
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
    assert vif.idxmax() == "order_count" and vif.max() == pytest.approx(2.3538378370115867, abs=TOL)
    m = read_manifest(folder / "manifest.json")
    assert m["metrics"]["correlation_sample_size"] == 587
    assert m["metrics"]["strongest_pair_r"] == pytest.approx(0.7227, abs=5e-5)
    cohorts = pd.read_csv(folder / "cohorts.csv", dtype={"bucket": str})
    assert list(cohorts.columns) == ["cohort", "bucket", "count", "churned", "churn_rate", "lift", "hotspot"]
    tenure = cohorts[cohorts["cohort"] == "tenure"].set_index("bucket")
    assert tenure["count"].to_dict() == {"0-6": 384, "6-24": 483, "24+": 71}
    assert tenure.loc["0-6", "churn_rate"] == pytest.approx(0.2890625, abs=TOL)
    zero = cohorts[cohorts["cohort"] == "tenure_zero"].iloc[0]
    assert (zero["count"], round(zero["churn_rate"], 12)) == (190, round(99 / 190, 12))
    cod = cohorts[(cohorts["cohort"] == "preferred_payment_mode") & (cohorts["bucket"] == "COD")].iloc[0]
    assert (cod["count"], cod["churn_rate"]) == (93, 0.2473118279569892)
    drops = pd.read_csv(folder / "drop_candidates.csv")
    assert list(drops.columns) == ["feature", "reasons", "rule", "kind", "p_value", "effect_size"]
    assert drops.loc[0, "reasons"] == "p 0.9 >= 0.05 and |d| 0.022 < 0.2"
    assert drops["feature"].tolist() == [
        "hour_spend_on_app",
        "number_of_address",
        "coupon_used",
        "order_amount_hike_from_last_year",
        "gender",
        "city_tier",
        "preferred_payment_mode",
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
    assert complain[1] == "categorical" and complain[3] == pytest.approx(0.2227322264040108, abs=TOL)
