import json
import math

import numpy as np
import pytest

from churnguard.core.config import load_model_config
from churnguard.stages.stage3_feature_engineering.bundle import BUNDLE_FORMAT, FeatureBundle, to_model_frame
from churnguard.stages.stage3_feature_engineering.engineer import ENGINEERED_FEATURES, FeatureEngineer, FeatureSpec
from churnguard.stages.stage3_feature_engineering.imputer import RawImputer
from fakes import synthetic_customers

SEC = load_model_config().section("stage3-feature_engineering")


def _train(n=400, seed=0):
    df = synthetic_customers(n=n, churners=n // 6, seed=seed)
    rng = np.random.default_rng(seed)
    df["preferred_payment_mode"] = rng.choice(["COD", "Credit Card", "Debit Card", "E wallet", "UPI"], n)
    df["preferred_login_device"] = rng.choice(["Mobile Phone", "Computer"], n)
    df["preferred_order_cat"] = rng.choice(["Grocery", "Fashion", "Mobile", "Laptop & Accessory", "Others"], n)
    df["marital_status"] = rng.choice(["Single", "Married", "Divorced"], n)
    df["complain"] = rng.integers(0, 2, n)
    df["hour_spend_on_app"] = rng.integers(0, 5, n).astype(float)
    df["number_of_address"] = rng.integers(1, 12, n)
    df.loc[rng.choice(n, 30, replace=False), "hour_spend_on_app"] = np.nan
    return df


def test_imputer_uses_train_medians_and_zero_for_coupons():
    df = _train()
    df.loc[:9, "coupon_used"] = np.nan
    imp = RawImputer.fit(df, SEC["impute_median"], SEC["impute_zero"])
    assert imp.medians["tenure_months"] == float(df["tenure_months"].median())
    out = imp.transform(df)
    assert out[SEC["impute_median"] + SEC["impute_zero"]].isna().sum().sum() == 0
    assert (out.loc[:9, "coupon_used"] == 0.0).all()
    assert RawImputer.from_dict(json.loads(json.dumps(imp.to_dict()))).medians == imp.medians


def test_model_frame_is_indexed_by_customer_id_in_mapping_order():
    frame = to_model_frame(_train())
    assert frame.index.name == "customer_id" and list(frame.columns)[-1] == "churn"
    assert "split" not in frame.columns and len(frame.columns) == 19


def test_engineer_round_trip_is_exact():
    spec = FeatureSpec.from_section(SEC)
    frame = to_model_frame(RawImputer.fit(_train(), SEC["impute_median"], SEC["impute_zero"]).transform(_train()))
    eng = FeatureEngineer(spec).fit(frame)
    again = FeatureEngineer.from_dict(spec, json.loads(json.dumps(eng.to_dict())))
    a, b = eng.transform(frame), again.transform(frame)
    assert a.equals(b) and set(ENGINEERED_FEATURES) <= set(a.columns)
    assert len(a.columns) == 32 and "churn" not in a.columns and "complain" not in a.columns


def test_bundle_has_38_inputs_and_survives_nulls():
    train = _train()
    bundle = FeatureBundle.fit(SEC, train)
    assert len(bundle.feature_names) == SEC["expected_inputs"] == 38
    raw = train.head(3).copy()
    for col in SEC["impute_median"] + SEC["impute_zero"]:
        raw[col] = math.nan
    x = bundle.transform(raw)
    assert x.shape == (3, 38) and np.isfinite(x).all()


def test_bundle_save_load_gives_identical_bytes(tmp_path):
    train = _train()
    bundle = FeatureBundle.fit(SEC, train)
    path = tmp_path / "feature_bundle.json"
    bundle.save(path)
    data = json.loads(path.read_text())
    assert data["format"] == BUNDLE_FORMAT == "churnguard.feature_bundle/2"
    assert list(data) == [
        "format",
        "spec",
        "imputer",
        "engineer",
        "preprocessor",
        "feature_names",
        "feature_sources",
        "input_columns",
    ]
    assert FeatureBundle.load(path).transform(train).tobytes() == bundle.transform(train).tobytes()
    path.write_text(json.dumps({**data, "format": "churnguard.feature_bundle/1"}))
    with pytest.raises(ValueError, match="feature_bundle/2"):
        FeatureBundle.load(path)


def test_unseen_level_falls_back_to_the_column_train_churn_rate():
    train = _train()
    train.loc[train.index[:20], "marital_status"] = np.nan  # each column's own rate uses its non-null rows
    eng = FeatureEngineer(FeatureSpec.from_section(SEC)).fit(train)
    new = train.head(2).copy()
    new["preferred_order_cat"] = "Unseen"
    new["marital_status"] = "Unseen"
    out = eng.transform(new)
    assert out["order_cat_risk"].tolist() == pytest.approx([train["churn"].mean()] * 2)
    marital = train.loc[train["marital_status"].notna(), "churn"].mean()
    assert out["marital_risk"].tolist() == pytest.approx([marital] * 2)
    again = FeatureEngineer.from_dict(eng.spec, json.loads(json.dumps(eng.to_dict())))
    assert again.transform(new)["marital_risk"].tolist() == pytest.approx([marital] * 2)


def test_a_legacy_bundle_without_fallback_rates_fills_unseen_levels_with_the_complain_mean():
    eng = FeatureEngineer(FeatureSpec.from_section(SEC)).fit(_train())
    legacy = eng.to_dict()
    del legacy["fallback_rates"]  # bundles saved before v3.0.0
    old = FeatureEngineer.from_dict(eng.spec, json.loads(json.dumps(legacy)))
    new = _train().head(2).copy()
    new["preferred_order_cat"] = "Unseen"
    complain_mean = sum(eng.target_rates["complain"].values()) / len(eng.target_rates["complain"])
    assert old.transform(new)["order_cat_risk"].tolist() == pytest.approx([complain_mean] * 2)
    assert eng.transform(new)["order_cat_risk"].tolist() != pytest.approx([complain_mean] * 2)
