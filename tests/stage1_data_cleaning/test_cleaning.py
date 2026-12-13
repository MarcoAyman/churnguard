import math

import pandas as pd
import pytest

from churnguard.core.config import load_model_config
from churnguard.stages.stage1_data_cleaning.cleaning import (
    UnmappedValue,
    check_schema,
    clip_ranges,
    dedupe_id,
    exact_pairs,
    normalise_aliases,
    pg_numeric,
    reject_rows,
    to_canonical,
)

CFG = load_model_config()
SEC = CFG.section("stage1-data_cleaning")


def test_pg_numeric_removes_float_noise():
    assert pg_numeric(235.91000000000003, "0.01") == 235.91
    assert pg_numeric(12.25, "0.1") == 12.2  # half to even; see the note below the test
    assert math.isnan(pg_numeric(math.nan, "0.1"))


def test_check_schema():
    cols = CFG.section("stage0-ingest")["columns"]
    check_schema(pd.DataFrame(columns=cols), cols)
    with pytest.raises(ValueError, match="missing: Churn"):
        check_schema(pd.DataFrame(columns=[c for c in cols if c != "Churn"]), cols)


def test_dedupe_id_keeps_the_first_row():
    raw = pd.DataFrame({"CustomerID": [1, 1, 2], "x": [10, 11, 12]})
    kept, removed = dedupe_id(raw, "CustomerID")
    assert removed == 1 and kept["x"].tolist() == [10, 12]


def test_aliases_are_counted_and_unknown_values_fail():
    raw = pd.DataFrame(
        {
            "PreferredPaymentMode": ["CC", "UPI", "Cash on Delivery", "CC"],
            "PreferredLoginDevice": ["Phone", "Computer", "Mobile Phone", "Phone"],
            "PreferedOrderCat": ["Mobile Phone", "Mobile", "Grocery", "Others"],
            "Gender": ["Male"] * 4,
            "MaritalStatus": ["Single"] * 4,
        }
    )
    out, records = normalise_aliases(raw, SEC["aliases"], SEC["allowed"])
    assert out["PreferredPaymentMode"].tolist() == ["Credit Card", "UPI", "COD", "Credit Card"]
    assert [(r["column"], r["from"], r["to"], r["rows"]) for r in records] == [
        ("PreferredPaymentMode", "CC", "Credit Card", 2),
        ("PreferredPaymentMode", "Cash on Delivery", "COD", 1),
        ("PreferredLoginDevice", "Phone", "Mobile Phone", 2),
        ("PreferedOrderCat", "Mobile Phone", "Mobile", 1),
    ]
    raw.loc[0, "Gender"] = "Robot"
    with pytest.raises(UnmappedValue, match="Gender: 'Robot'"):
        normalise_aliases(raw, SEC["aliases"], SEC["allowed"])


def test_clip_records_one_row_per_column():
    df = pd.DataFrame({"CityTier": [0, 2, 9], "Tenure": [1.0, math.nan, 300.0]})
    out, records = clip_ranges(df, {"CityTier": [1, 3], "Tenure": [0, 200]})
    assert out["CityTier"].tolist() == [1, 2, 3] and out["Tenure"].tolist()[2] == 200.0
    assert math.isnan(out["Tenure"].tolist()[1])
    assert [(r["column"], r["rows"]) for r in records] == [("CityTier", 2), ("Tenure", 1)]


def test_reject_rows():
    df = pd.DataFrame({"CustomerID": [1, None, 3, 4], "Churn": [0, 1, None, 2]})
    kept, rejected = reject_rows(df, "CustomerID", "Churn", [0, 1])
    assert kept["CustomerID"].tolist() == [1] and len(rejected) == 3
    assert rejected["reason"].tolist() == ["null id", "null label", "label not in [0, 1]"]


def test_to_canonical_and_exact_pairs():
    raw = pd.DataFrame(
        [{c: v for c, v in zip(CFG.section("stage0-ingest")["columns"], ROW, strict=True)} for _ in range(2)]
    )
    raw.loc[1, "CustomerID"] = 50002
    frame = to_canonical(raw, CFG.mapping)
    assert list(frame.columns) == ["customer_id", *CFG.mapping["columns"].values(), "churn"]
    assert frame["customer_id"].tolist() == [50001, 50002]
    assert frame.loc[0, "cashback_amount"] == 235.91
    assert exact_pairs(frame) == 1


ROW = [
    50001,
    0,
    4.0,
    "Mobile Phone",
    1,
    9.0,
    "UPI",
    "Male",
    3.0,
    3,
    "Fashion",
    3,
    "Single",
    2,
    0,
    12.0,
    1.0,
    2.0,
    3.0,
    235.91000000000003,
]


@pytest.mark.data
def test_on_the_real_file():
    from churnguard.core.paths import REPO_ROOT

    raw = pd.read_excel(REPO_ROOT / "data/raw/E_Commerce_Dataset.xlsx", sheet_name="E Comm")
    out, records = normalise_aliases(raw, SEC["aliases"], SEC["allowed"])
    assert {r["from"]: r["rows"] for r in records} == {
        "CC": 273,
        "Cash on Delivery": 149,
        "Phone": 1231,
        "Mobile Phone": 1271,
    }
    clipped, clip_records = clip_ranges(out, SEC["clip"])
    assert len(clip_records) == 12 and sum(r["rows"] for r in clip_records) == 0
    frame = to_canonical(clipped, CFG.mapping)
    assert frame.shape == (5630, 20) and exact_pairs(frame) == 557
