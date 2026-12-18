import math

import pandas as pd

from churnguard.core.config import load_model_config
from churnguard.core.contract.customers import (
    INPUT_COLUMNS,
    NULLABLE,
    RANGES,
    TEXT_ALLOWED,
    scoreable_mask,
    violations,
)
from fakes import CUSTOMER_ROW


def test_input_columns_follow_the_mapping():
    cfg = load_model_config()
    assert list(INPUT_COLUMNS) == list(cfg.mapping["columns"].values())
    assert list(CUSTOMER_ROW) == list(INPUT_COLUMNS)
    assert NULLABLE == {
        "tenure_months",
        "warehouse_to_home",
        "hour_spend_on_app",
        "order_amount_hike_from_last_year",
        "coupon_used",
        "order_count",
        "day_since_last_order",
    }


def test_allowed_values_match_the_config():
    cfg = load_model_config()
    raw_to_canonical = cfg.mapping["columns"]
    allowed = cfg.section("stage1-data_cleaning")["allowed"]
    assert {raw_to_canonical[k]: tuple(v) for k, v in allowed.items()} == TEXT_ALLOWED
    assert RANGES["city_tier"] == (1, 3) and RANGES["satisfaction_score"] == (1, 5)


def test_a_valid_frame_has_no_violations():
    assert violations(pd.DataFrame([CUSTOMER_ROW, {**CUSTOMER_ROW, "tenure_months": math.nan}])).empty


def test_each_rule_is_reported():
    bad = pd.DataFrame(
        [
            {**CUSTOMER_ROW, "gender": "Robot"},
            {**CUSTOMER_ROW, "city_tier": 4},
            {**CUSTOMER_ROW, "cashback_amount": math.nan},
            {**CUSTOMER_ROW, "number_of_address": 2.5},
        ]
    )
    got = violations(bad)
    assert list(got.columns) == ["row_index", "column", "value", "rule"]
    assert got[["row_index", "column", "rule"]].values.tolist() == [
        [0, "gender", "not_allowed"],
        [1, "city_tier", "out_of_range"],
        [2, "cashback_amount", "null"],
        [3, "number_of_address", "not_integer"],
    ]
    missing = violations(pd.DataFrame([CUSTOMER_ROW]).drop(columns=["complain"]))
    assert missing[["column", "rule"]].values.tolist() == [["complain", "missing_column"]]


def test_scoreable_mask_is_the_production_rule():
    # scoreable = tenure_months >= 1 and order_count >= 1; a NULL in either is not scoreable
    frame = pd.DataFrame(
        {
            "tenure_months": [0.0, 1.0, math.nan, 0.5, 30.0, 5.0, 5.0, 1.0, math.nan],
            "order_count": [3.0, 1.0, 2.0, 2.0, 7.0, 0.0, math.nan, 0.0, math.nan],
        }
    )
    assert scoreable_mask(frame).tolist() == [False, True, False, False, True, False, False, False, False]


def test_scoreable_mask_handles_nullable_integer_columns():
    frame = pd.DataFrame(
        {
            "tenure_months": pd.array([1, None, 2], dtype="Int64"),
            "order_count": pd.array([1, 1, None], dtype="Int64"),
        }
    )
    assert scoreable_mask(frame).tolist() == [True, False, False]
