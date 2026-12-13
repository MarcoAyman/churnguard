import numpy as np
import pandas as pd

from churnguard.core.config import load_model_config
from churnguard.core.contract.customers import INPUT_COLUMNS
from churnguard.stages.stage3_feature_engineering.decisions import decide
from churnguard.stages.stage3_feature_engineering.dictionary import ENGINEERED_DESCRIPTIONS, feature_dictionary
from churnguard.stages.stage3_feature_engineering.engineer import ENGINEERED_FEATURES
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
    assert list(d.columns) == ["feature", "kind", "decision", "reason", "evidence"]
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


def test_a_weak_target_encoded_feature_is_flagged():
    weak = CAT.copy()
    weak.loc[weak["feature"] == "marital_status", "cramers_v"] = 0.10
    d = decide(weak, NUM, DROPS, SEC).set_index("feature")
    assert d.loc["marital_status", "decision"] == "target_encode"
    assert d.loc["marital_status", "reason"].startswith("WARN")


def test_dictionary_and_feature_tests():
    assert set(ENGINEERED_DESCRIPTIONS) == set(ENGINEERED_FEATURES)
    names = ["tenure_months", "complain_risk", "gender_Male"]
    dic = feature_dictionary(names, ["tenure_months", "complain", "gender"])
    assert dic["kind"].tolist() == ["raw_numeric", "engineered", "one_hot"] and dic["description"].str.len().min() > 0
    rng = np.random.default_rng(0)
    eng = pd.DataFrame({f: rng.normal(size=200) for f in ENGINEERED_FEATURES})
    y = pd.Series(rng.integers(0, 2, 200))
    t = engineered_feature_tests(eng, y, alpha=0.05, d_bands=[0.2, 0.5, 0.8])
    assert t["feature"].tolist() == ENGINEERED_FEATURES and {"cohens_d", "p_value", "signal"} <= set(t.columns)
