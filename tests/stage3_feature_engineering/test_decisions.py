import numpy as np
import pandas as pd

from churnguard.core.config import load_model_config
from churnguard.core.contract.customers import INPUT_COLUMNS
from churnguard.stages.stage3_feature_engineering.decisions import decide
from churnguard.stages.stage3_feature_engineering.dictionary import feature_dictionary
from churnguard.stages.stage3_feature_engineering.engineer import ENGINEERED_FEATURES, FeatureEngineer, FeatureSpec
from churnguard.stages.stage3_feature_engineering.feature_tests import engineered_feature_tests

SEC = load_model_config().section("stage3-feature_engineering")
CAT = pd.DataFrame(
    {
        "feature": [
            "gender",
            "city_tier",
            "marital_status",
            "preferred_payment_mode",
            "preferred_login_device",
            "preferred_order_cat",
            "complain",
        ],
        "cramers_v": [0.025, 0.067, 0.179, 0.091, 0.044, 0.202, 0.284],
        "p_value": [0.34, 0.04, 7e-11, 0.017, 0.096, 4e-12, 2.5e-27],
    }
)
NUM = pd.DataFrame({"feature": SEC["numeric"], "cohens_d": [-1.0] * 11, "p_value": [1e-5] * 11})
DROPS = pd.DataFrame({"feature": ["order_count", "gender"], "kind": ["numeric", "categorical"]})


def test_every_input_and_engineered_feature_gets_one_decision():
    d = decide(CAT, NUM, DROPS, SEC)
    assert list(d.columns) == ["feature", "kind", "decision", "rule", "evidence", "reason", "drop_candidate"]
    assert d["feature"].tolist() == list(INPUT_COLUMNS) + ENGINEERED_FEATURES
    by = d.set_index("feature")["decision"]
    assert (by["complain"], by["gender"], by["city_tier"], by["tenure_months"], by["complain_risk"]) == (
        "target_encode",
        "one_hot",
        "passthrough",
        "scale",
        "keep_engineered",
    )
    assert "drop candidate kept" in d.set_index("feature").loc["order_count", "reason"]
    flagged = d.set_index("feature")["drop_candidate"]
    assert sorted(flagged[flagged].index) == ["gender", "order_count"]
    rule = d.set_index("feature")["rule"]
    assert (rule["complain"], rule["gender"]) == ("Cramer's V >= 0.15", "Cramer's V < 0.15")


def test_a_weak_target_encoded_feature_is_flagged():
    weak = CAT.copy()
    weak.loc[weak["feature"] == "marital_status", "cramers_v"] = 0.10
    d = decide(weak, NUM, DROPS, SEC).set_index("feature")
    assert d.loc["marital_status", "decision"] == "target_encode"
    assert d.loc["marital_status", "reason"].startswith("WARN")


def test_dictionary_holds_the_17_features_with_their_fitted_parameters():
    rng = np.random.default_rng(0)
    frame = pd.DataFrame(
        {
            "complain": rng.integers(0, 2, 200),
            "preferred_order_cat": rng.choice(["Mobile", "Grocery"], 200),
            "marital_status": rng.choice(["Single", "Married"], 200),
            "warehouse_to_home": rng.integers(5, 30, 200).astype(float),
            "number_of_address": rng.integers(1, 12, 200).astype(float),
            "churn": rng.integers(0, 2, 200),
        }
    )
    eng = FeatureEngineer(FeatureSpec.from_section(SEC)).fit(frame)
    dic = feature_dictionary(eng).set_index("feature")
    assert dic.index.tolist() == ENGINEERED_FEATURES
    assert list(dic.columns) == ["family", "formula", "source_columns", "fitted_parameter", "business_reason"]
    assert dic["family"].value_counts().to_dict() == {
        "contract risk": 5,
        "target encoded": 3,
        "financial stress": 3,
        "service dependency": 3,
        "engagement decay": 3,
    }
    assert f"{eng.address_iqr_cap:g}" in dic.loc["platform_embeddedness_score", "fitted_parameter"]
    for dst, src in (("complain_risk", "complain"), ("order_cat_risk", "preferred_order_cat")):
        unseen = f"unseen levels {eng.fallback_rates[src]:.4f} (the column's own train churn rate)"
        assert dic.loc[dst, "fitted_parameter"].endswith(unseen)
    assert dic.loc["tenure_segment", "formula"] == "tenure_months 0 to 6, 6 to 24, 24+ gives 0, 1, 2"
    assert dic["business_reason"].str.len().min() > 0


def test_feature_tests_report_variance_and_constants():
    rng = np.random.default_rng(0)
    eng = pd.DataFrame({f: rng.normal(size=200) for f in ENGINEERED_FEATURES})
    eng["order_value_declining_flag"] = 0
    y = pd.Series(rng.integers(0, 2, 200))
    t = engineered_feature_tests(eng, y, alpha=0.05, d_bands=[0.2, 0.5, 0.8])
    assert t["feature"].tolist() == ENGINEERED_FEATURES
    assert list(t.columns)[:5] == ["feature", "cohens_d", "p_value", "variance", "constant"]
    by = t.set_index("feature")
    assert by["constant"].sum() == 1 and bool(by.loc["order_value_declining_flag", "constant"])
    assert by.loc["complain_risk", "variance"] == eng["complain_risk"].var()
