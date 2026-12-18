"""The customer contract: the 18 model inputs and their rules, shared by training (stage 1) and scoring (P3).

A plain rule table (P2 may wrap it in Pandera). The rules mirror the DB enums and CHECKs of training_rows.
"""

from __future__ import annotations

import pandas as pd

INPUT_COLUMNS: tuple[str, ...] = (
    "gender",
    "city_tier",
    "marital_status",
    "preferred_payment_mode",
    "preferred_login_device",
    "preferred_order_cat",
    "tenure_months",
    "order_count",
    "day_since_last_order",
    "hour_spend_on_app",
    "number_of_address",
    "number_of_device_registered",
    "coupon_used",
    "cashback_amount",
    "order_amount_hike_from_last_year",
    "warehouse_to_home",
    "satisfaction_score",
    "complain",
)
TEXT_ALLOWED: dict[str, tuple[str, ...]] = {
    "preferred_payment_mode": ("COD", "Credit Card", "Debit Card", "E wallet", "UPI"),
    "preferred_login_device": ("Mobile Phone", "Computer"),
    "preferred_order_cat": ("Grocery", "Fashion", "Mobile", "Laptop & Accessory", "Others"),
    "gender": ("Male", "Female"),
    "marital_status": ("Single", "Married", "Divorced"),
}
RANGES: dict[str, tuple[float, float]] = {  # inclusive; same bounds as the stage 1 clip and the DB CHECKs
    "city_tier": (1, 3),
    "satisfaction_score": (1, 5),
    "complain": (0, 1),
    "number_of_device_registered": (1, 10),
    "number_of_address": (1, 100),
    "tenure_months": (0, 200),
    "warehouse_to_home": (0.1, 500),
    "hour_spend_on_app": (0, 24),
    "order_count": (0, 500),
    "coupon_used": (0, 200),
    "day_since_last_order": (0, 365),
    "cashback_amount": (0, 10000),
    "order_amount_hike_from_last_year": (-1000, 1000),
}
INTEGER_COLUMNS: tuple[str, ...] = (
    "city_tier",
    "satisfaction_score",
    "complain",
    "number_of_device_registered",
    "number_of_address",
    "order_count",
    "coupon_used",
    "day_since_last_order",
)
NULLABLE: frozenset[str] = frozenset(
    {
        "tenure_months",
        "warehouse_to_home",
        "hour_spend_on_app",
        "order_amount_hike_from_last_year",
        "coupon_used",
        "order_count",
        "day_since_last_order",
    }
)


def violations(frame: pd.DataFrame) -> pd.DataFrame:
    """One row per broken rule: row_index (position), column, value, rule.

    Rules, checked per column in INPUT_COLUMNS order: missing_column, null, not_allowed, out_of_range, not_integer.
    A null in a NULLABLE column is fine. Rows are sorted by (row_index, column order).
    """
    rows: list[tuple] = []
    for col in INPUT_COLUMNS:
        if col not in frame.columns:
            rows.append((None, col, None, "missing_column"))
            continue
        for pos, value in enumerate(frame[col].tolist()):
            if value is None or (isinstance(value, float) and value != value):
                if col not in NULLABLE:
                    rows.append((pos, col, value, "null"))
            elif col in TEXT_ALLOWED:
                if value not in TEXT_ALLOWED[col]:
                    rows.append((pos, col, value, "not_allowed"))
            else:
                lo, hi = RANGES[col]
                if not lo <= float(value) <= hi:
                    rows.append((pos, col, value, "out_of_range"))
                elif col in INTEGER_COLUMNS and float(value) != int(float(value)):
                    rows.append((pos, col, value, "not_integer"))
    out = pd.DataFrame(rows, columns=["row_index", "column", "value", "rule"])
    order = {c: i for i, c in enumerate(INPUT_COLUMNS)}
    out["_c"] = out["column"].map(order)
    return (
        out.sort_values(["row_index", "_c"], na_position="first", kind="stable")
        .drop(columns="_c")
        .reset_index(drop=True)
    )


GATE_COLUMNS: tuple[str, ...] = ("tenure_months", "order_count")


def gate_complete_mask(frame: pd.DataFrame) -> pd.Series:
    """Customers a live file may hold: tenure_months and order_count both present (the live schema rejects a NULL
    in either, the row is quarantined). Training data has such rows and the model is fitted on them, but no live
    population contains them, so the monitoring references and the simulator leave them out."""
    return frame[list(GATE_COLUMNS)].notna().all(axis=1)


def scoreable_mask(frame: pd.DataFrame) -> pd.Series:
    """Customers the model may score: tenure_months >= 1 and order_count >= 1. Everyone else goes to ONBOARDING
    and is never scored. A NULL in either column is not scoreable (live files quarantine those rows anyway).

    The one Python copy of the rule: training metrics (*_scoreable), monitoring references, the simulator and the
    API all call this. It must equal customers.is_scoreable in db/migrations/0004_operations_tables.sql
    (GENERATED ALWAYS AS (tenure_months >= 1 AND order_count >= 1)); tests/db pins the two against each other."""
    return (frame["tenure_months"] >= 1).fillna(False) & (frame["order_count"] >= 1).fillna(False)
