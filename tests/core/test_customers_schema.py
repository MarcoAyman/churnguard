import pandas as pd

from churnguard.core.contract.customers_schema import (
    REQUIRED_RAW,
    to_canonical,
    unseen_levels,
    validate_customers,
)
from fakes import CUSTOMER_ROW

MAPPING = {
    "id": "CustomerID",
    "columns": {
        "Gender": "gender",
        "CityTier": "city_tier",
        "MaritalStatus": "marital_status",
        "PreferredPaymentMode": "preferred_payment_mode",
        "PreferredLoginDevice": "preferred_login_device",
        "PreferedOrderCat": "preferred_order_cat",
        "Tenure": "tenure_months",
        "OrderCount": "order_count",
        "DaySinceLastOrder": "day_since_last_order",
        "HourSpendOnApp": "hour_spend_on_app",
        "NumberOfAddress": "number_of_address",
        "NumberOfDeviceRegistered": "number_of_device_registered",
        "CouponUsed": "coupon_used",
        "CashbackAmount": "cashback_amount",
        "OrderAmountHikeFromlastYear": "order_amount_hike_from_last_year",
        "WarehouseToHome": "warehouse_to_home",
        "SatisfactionScore": "satisfaction_score",
        "Complain": "complain",
    },
}
ALIASES = {
    "PreferredPaymentMode": {"CC": "Credit Card", "Cash on Delivery": "COD"},
    "PreferredLoginDevice": {"Phone": "Mobile Phone"},
    "PreferedOrderCat": {"Mobile Phone": "Mobile"},
}
RAW_OF = {v: k for k, v in MAPPING["columns"].items()}


def _raw_frame(n=100, bad=20):
    rows = []
    for i in range(n):
        rows.append({"CustomerID": f"C-{i:04d}", **{RAW_OF[k]: v for k, v in CUSTOMER_ROW.items()}})
    kinds = [("CityTier", 4), ("Tenure", -1.0), ("Gender", "Unknown"), ("OrderCount", None)]
    for j in range(bad):
        column, value = kinds[j % 4]
        row = {"CustomerID": f"BAD-{j:03d}", **{RAW_OF[k]: v for k, v in CUSTOMER_ROW.items()}}
        row[column] = value
        rows.append(row)
    return pd.DataFrame(rows)


def test_required_raw_columns_are_the_id_and_the_18_inputs():
    assert REQUIRED_RAW(MAPPING)[0] == "CustomerID" and len(REQUIRED_RAW(MAPPING)) == 19


def test_twenty_planted_bad_rows_give_twenty_quarantined_rows_with_named_checks():
    frame, missing, extra = to_canonical(_raw_frame(), MAPPING, ALIASES)
    assert missing == [] and extra == []
    result = validate_customers(frame)
    assert len(result.valid) == 100 and len(result.quarantined) == 20
    checks = {(c["column"], c["check"]) for fc in result.quarantined["failed_checks"] for c in fc}
    assert checks == {
        ("city_tier", "range"),
        ("tenure_months", "range"),
        ("gender", "allowed"),
        ("order_count", "not_null"),
    }
    assert result.quarantined["row_number"].tolist() == list(range(102, 122))
    assert result.failures_per_check == {
        "city_tier:range": 5,
        "tenure_months:range": 5,
        "gender:allowed": 5,
        "order_count:not_null": 5,
    }


def test_a_missing_column_is_reported_before_validation():
    raw = _raw_frame(5, 0).drop(columns=["OrderCount"]).assign(Order_Count=1)
    _, missing, extra = to_canonical(raw, MAPPING, ALIASES)
    assert missing == ["OrderCount"] and extra == ["Order_Count"]


def test_aliases_apply_before_the_contract():
    raw = _raw_frame(3, 0)
    raw.loc[0, "PreferredPaymentMode"] = "CC"
    frame, _, _ = to_canonical(raw, MAPPING, ALIASES)
    assert frame.loc[0, "preferred_payment_mode"] == "Credit Card"
    assert len(validate_customers(frame).valid) == 3


def test_unseen_levels_are_counted_on_the_received_rows():
    raw = _raw_frame(10, 0)
    raw.loc[:2, "PreferredPaymentMode"] = "BNPL"
    frame, _, _ = to_canonical(raw, MAPPING, ALIASES)
    assert unseen_levels(frame) == {"preferred_payment_mode": {"BNPL": 3}}
    assert len(validate_customers(frame).quarantined) == 3


def test_duplicate_ids_and_bad_ids_are_quarantined():
    raw = _raw_frame(4, 0)
    raw.loc[1, "CustomerID"] = "C-0000"
    raw.loc[2, "CustomerID"] = "no spaces allowed"
    frame, _, _ = to_canonical(raw, MAPPING, ALIASES)
    result = validate_customers(frame)
    assert sorted(result.quarantined["row_number"]) == [2, 3, 4]
