"""Per-customer reasons (ported from AGENTIC/explain/reasons.py, English only). The SHAP values of every model
input that comes from one source column are summed into one contribution per column; columns are ranked and only
positive ones are kept; each is rendered with the customer's own value."""

from __future__ import annotations

import numpy as np
import pandas as pd

# Plain-language labels per reason group (a source column or a multi-source engineered feature).
LABELS = {
    "gender": "Gender",
    "preferred_payment_mode": "Preferred payment mode",
    "preferred_login_device": "Preferred login device",
    "preferred_order_cat": "Preferred order category",
    "marital_status": "Marital status",
    "city_tier": "City tier",
    "tenure_months": "Tenure (months)",
    "order_count": "Order count",
    "day_since_last_order": "Days since last order",
    "hour_spend_on_app": "Hours on app",
    "number_of_address": "Number of addresses",
    "number_of_device_registered": "Devices registered",
    "coupon_used": "Coupons used",
    "cashback_amount": "Cashback amount",
    "order_amount_hike_from_last_year": "Order amount change vs last year (%)",
    "warehouse_to_home": "Warehouse-to-home distance",
    "satisfaction_score": "Satisfaction score",
    "discount_dependency_ratio": "Coupons per order",
    "cashback_per_order": "Cashback per order",
    "platform_embeddedness_score": "Platform embeddedness",
    "address_per_tenure_ratio": "Addresses per month of tenure",
    "recency_risk_score": "Days since last order relative to tenure",
    "order_frequency_normalized": "Orders per month of tenure",
    "silent_dissatisfaction_flag": "Low satisfaction without a complaint",
    "complaint_satisfaction_interaction": "Complaint x low satisfaction",
}

INPUTS = {
    "discount_dependency_ratio": ("coupon_used", "order_count"),
    "cashback_per_order": ("cashback_amount", "order_count"),
    "platform_embeddedness_score": ("number_of_address", "number_of_device_registered"),
    "address_per_tenure_ratio": ("number_of_address", "tenure_months"),
    "recency_risk_score": ("day_since_last_order", "tenure_months"),
    "order_frequency_normalized": ("order_count", "tenure_months"),
    "silent_dissatisfaction_flag": ("satisfaction_score", "complain"),
    "complaint_satisfaction_interaction": ("complain", "satisfaction_score"),
}
INPUT_FORMAT = {
    "coupon_used": "{} coupons",
    "order_count": "{} orders",
    "cashback_amount": "cashback {}",
    "number_of_address": "{} addresses",
    "number_of_device_registered": "{} devices",
    "tenure_months": "tenure {} months",
    "day_since_last_order": "{} days since last order",
    "satisfaction_score": "satisfaction {}",
}
FLAGS = {"silent_dissatisfaction_flag"}
PER_ORDER = {"discount_dependency_ratio", "cashback_per_order"}  # undefined for a customer with 0 orders


class SourceColumnShap:
    """Gate 1.4, B1, shared by the audit explainer and the demo scorer.

    A one-hot indicator that is 0 for a customer can carry a positive SHAP value ("not having this level raises the
    risk"); printing it as `column = level` states a value the customer does not have. So the SHAP values of every
    model input that comes from ONE source column are SUMMED into one contribution per column (through an F x C 0/1
    matrix); columns are ranked by that sum and only positive ones are kept. The caller renders each kept column with
    the customer's own value.
    """

    def __init__(self, columns: list[str], sources: list[str]) -> None:
        index = {c: i for i, c in enumerate(columns)}
        self.columns = list(columns)
        self.matrix = np.zeros((len(sources), len(columns)))
        for j, src in enumerate(sources):
            self.matrix[j, index[src]] = 1.0

    def per_column(self, contrib: np.ndarray) -> np.ndarray:
        """(n, F) SHAP values -> (n, C) contributions per source column."""
        return contrib @ self.matrix

    @staticmethod
    def top_positive(row: np.ndarray, k: int) -> list[int]:
        """Indices of the k largest contributions, positive ones only, ties in column order."""
        return [int(j) for j in np.argsort(-row, kind="stable")[:k] if row[j] > 0]


def _number(value) -> str:
    if value is None or pd.isna(value):
        return "missing"
    v = float(value)
    return str(int(v)) if v.is_integer() else f"{v:.2f}"


def _plain(value):
    if value is None or pd.isna(value):
        return None
    return int(value) if float(value).is_integer() else round(float(value), 6)


def reason_label(group: str, raw: pd.Series, engineered: pd.Series) -> tuple[object, str]:
    """(value, label): the customer's raw value for a source column, the engineered value for a multi-source
    feature (with its inputs in brackets)."""
    if group == "complain":
        filed = int(raw[group]) == 1
        return int(raw[group]), "Filed a complaint" if filed else "No complaint filed"
    label = LABELS.get(group, group.replace("_", " ").capitalize())
    if group in raw.index:
        value = raw[group]
        if isinstance(value, str):
            return value, f"{label}: {value}"
        return _plain(value), f"{label}: {_number(value)}"
    value = engineered.get(group)
    if group in FLAGS and value is not None and not pd.isna(value):
        shown = ("no", "yes")[int(value)]
    elif group in PER_ORDER and raw.get("order_count") == 0:
        shown = "n/a"
    else:
        shown = _number(value)
    parts = []
    for column in INPUTS.get(group, ()):
        if column == "complain":
            parts.append(("no complaint", "complaint")[int(raw[column])])
        else:
            parts.append(INPUT_FORMAT[column].format(_number(raw[column])))
    return _plain(value), f"{label}: {shown}" + (f" ({', '.join(parts)})" if parts else "")


def top_reasons(
    contrib: np.ndarray, sources: list[str], raw: pd.DataFrame, engineered: pd.DataFrame, k: int = 3
) -> list[list[dict]]:
    """For each row: up to k {feature, label, value, shap} objects, the source columns that raise the risk most."""
    grouper = SourceColumnShap(list(dict.fromkeys(sources)), sources)
    per_col = grouper.per_column(contrib)
    out = []
    for i in range(len(contrib)):
        reasons = []
        for j in SourceColumnShap.top_positive(per_col[i], k):
            group = grouper.columns[j]
            eng_row = engineered.iloc[i] if len(engineered.columns) else pd.Series(dtype=float)
            value, label = reason_label(group, raw.iloc[i], eng_row)
            reasons.append({"feature": group, "label": label, "value": value, "shap": round(float(per_col[i, j]), 6)})
        out.append(reasons)
    return out
