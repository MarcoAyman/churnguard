"""Feature engineering (port of AGENTIC/features/engineer.py:1-136; the pydantic config became FeatureSpec).

fit() learns the train-only parameters (target-encoding rates, warehouse log median, address IQR cap);
transform() applies the five feature groups. The fitted parameters round-trip through to_dict()/from_dict()
without rounding, so the scorer's engineer equals the one that trained the model.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import asdict, dataclass

import numpy as np
import pandas as pd

TARGET = "churn"

ENGINEERED_FEATURES = [
    "complain_risk",
    "order_cat_risk",
    "marital_risk",
    "discount_dependency_ratio",
    "cashback_per_order",
    "order_value_declining_flag",
    "platform_embeddedness_score",
    "is_cod_user",
    "address_per_tenure_ratio",
    "recency_risk_score",
    "order_frequency_normalized",
    "app_engagement_tier",
    "tenure_segment",
    "is_new_customer",
    "silent_dissatisfaction_flag",
    "complaint_satisfaction_interaction",
    "warehouse_distance_risk",
]

# Engineered features computed from ONE raw column (besides the target encodings): their SHAP is summed into that
# column's reason, which then shows the customer's raw value.
SINGLE_SOURCE = {
    "is_cod_user": "preferred_payment_mode",
    "order_value_declining_flag": "order_amount_hike_from_last_year",
    "app_engagement_tier": "hour_spend_on_app",
    "warehouse_distance_risk": "warehouse_to_home",
    "tenure_segment": "tenure_months",
    "is_new_customer": "tenure_months",
}


@dataclass(frozen=True)
class FeatureSpec:
    """The engineer's settings; every field comes from the stage 3 config section."""

    target_encoded: dict[str, str]  # {"complain": "complain_risk", ...}
    one_hot: tuple[str, ...]
    passthrough: tuple[str, ...]
    numeric: tuple[str, ...]
    tenure_new_cutoff: float
    tenure_growing_cutoff: float
    is_new_cutoff: float
    app_bins: tuple[float, ...]
    satisfaction_dissatisfied_threshold: float

    @classmethod
    def from_section(cls, section: Mapping) -> FeatureSpec:
        return cls(
            target_encoded=dict(section["target_encoded"]),
            one_hot=tuple(section["one_hot"]),
            passthrough=tuple(section["passthrough"]),
            numeric=tuple(section["numeric"]),
            tenure_new_cutoff=float(section["tenure_new_cutoff"]),
            tenure_growing_cutoff=float(section["tenure_growing_cutoff"]),
            is_new_cutoff=float(section["is_new_cutoff"]),
            app_bins=tuple(float(b) for b in section["app_bins"]),
            satisfaction_dissatisfied_threshold=float(section["satisfaction_dissatisfied_threshold"]),
        )

    def to_dict(self) -> dict:
        data = asdict(self)
        for key in ("one_hot", "passthrough", "numeric", "app_bins"):
            data[key] = list(data[key])
        return data


class FeatureEngineer:
    """The five feature groups plus target encoding. Fit on the training split only."""

    EPS = 1e-6

    def __init__(self, spec: FeatureSpec) -> None:
        self.spec = spec
        self.target_rates: dict[str, dict] = {}
        self.fallback_rates: dict[str, float] = {}  # per column: train churn rate over its non-null rows
        self.warehouse_log_median: float | None = None
        self.address_iqr_cap: float | None = None

    @property
    def is_fitted(self) -> bool:
        return self.warehouse_log_median is not None

    @property
    def complain_rates(self) -> dict:
        return dict(self.target_rates["complain"])

    def fit(self, frame: pd.DataFrame) -> FeatureEngineer:
        for col in self.spec.target_encoded:
            self.target_rates[col] = frame.groupby(col)[TARGET].mean().to_dict()
            self.fallback_rates[col] = float(frame.loc[frame[col].notna(), TARGET].mean())
        self.warehouse_log_median = float(np.log1p(frame["warehouse_to_home"]).median())
        q1 = frame["number_of_address"].quantile(0.25)
        q3 = frame["number_of_address"].quantile(0.75)
        self.address_iqr_cap = float(q3 + 1.5 * (q3 - q1))
        return self

    def transform(self, frame: pd.DataFrame) -> pd.DataFrame:
        """Drops churn, preferred_order_cat, marital_status and complain; adds the 17 engineered columns."""
        if not self.is_fitted:
            raise RuntimeError("FeatureEngineer.transform() before fit()")
        x = frame.drop(columns=[TARGET], errors="ignore").copy()
        x = self._target_encoding(x)
        x = self._financial_stress(x)
        x = self._service_dependency(x)
        x = self._engagement_decay(x)
        x = self._contract_risk(x)
        return x.drop(columns=[c for c in ("preferred_order_cat", "marital_status") if c in x.columns])

    # -- groups ------------------------------------------------------------------------------------------------

    def _target_encoding(self, x: pd.DataFrame) -> pd.DataFrame:
        # Unseen categories fall back to the column's own train churn rate (v3.0.0; v1/v2 used the mean of the
        # complain rates for every column, which bundles saved without fallback_rates still reproduce).
        legacy = float(np.mean(list(self.target_rates["complain"].values())))
        for src, dst in self.spec.target_encoded.items():
            x[dst] = x[src].map(self.target_rates[src]).fillna(self.fallback_rates.get(src, legacy))
        return x

    def _financial_stress(self, x: pd.DataFrame) -> pd.DataFrame:
        x["discount_dependency_ratio"] = x["coupon_used"] / (x["order_count"] + self.EPS)
        x["cashback_per_order"] = x["cashback_amount"] / (x["order_count"] + self.EPS)
        x["order_value_declining_flag"] = (x["order_amount_hike_from_last_year"] < 0).astype(int)
        return x

    def _service_dependency(self, x: pd.DataFrame) -> pd.DataFrame:
        capped = x["number_of_address"].clip(upper=self.address_iqr_cap)
        x["platform_embeddedness_score"] = capped * 0.4 + x["number_of_device_registered"] * 0.6
        x["is_cod_user"] = (x["preferred_payment_mode"] == "COD").astype(int)
        x["address_per_tenure_ratio"] = x["number_of_address"] / (x["tenure_months"] + 1)
        return x

    def _engagement_decay(self, x: pd.DataFrame) -> pd.DataFrame:
        x["recency_risk_score"] = x["day_since_last_order"] / (x["tenure_months"] + 1)
        x["order_frequency_normalized"] = x["order_count"] / (x["tenure_months"] + 1)
        bins = list(self.spec.app_bins) + [float("inf")]
        x["app_engagement_tier"] = pd.cut(
            x["hour_spend_on_app"], bins=bins, labels=[0, 1, 2], include_lowest=True
        ).astype(int)
        return x

    def _contract_risk(self, x: pd.DataFrame) -> pd.DataFrame:
        c = self.spec
        x["tenure_segment"] = pd.cut(
            x["tenure_months"],
            bins=[-0.1, c.tenure_new_cutoff, c.tenure_growing_cutoff, float("inf")],
            labels=[0, 1, 2],
            include_lowest=True,
        ).astype(int)
        x["is_new_customer"] = (x["tenure_months"] <= c.is_new_cutoff).astype(int)
        x["silent_dissatisfaction_flag"] = (
            (x["satisfaction_score"] <= c.satisfaction_dissatisfied_threshold) & (x["complain"] == 0)
        ).astype(int)
        x["complaint_satisfaction_interaction"] = x["complain"] * (6 - x["satisfaction_score"])
        x["warehouse_distance_risk"] = (np.log1p(x["warehouse_to_home"]) > self.warehouse_log_median).astype(int)
        return x.drop(columns=["complain"])

    # -- persistence -------------------------------------------------------------------------------------------

    def to_dict(self) -> dict:
        return {
            "target_rates": {
                col: [[k, float(v)] for k, v in rates.items()] for col, rates in self.target_rates.items()
            },
            "fallback_rates": self.fallback_rates,
            "warehouse_log_median": self.warehouse_log_median,
            "address_iqr_cap": self.address_iqr_cap,
        }

    @classmethod
    def from_dict(cls, spec: FeatureSpec, data: dict) -> FeatureEngineer:
        eng = cls(spec)
        # Stored as [key, rate] pairs so int keys (complain 0/1) keep their type through JSON.
        eng.target_rates = {col: {k: v for k, v in pairs} for col, pairs in data["target_rates"].items()}
        eng.fallback_rates = {col: float(v) for col, v in data.get("fallback_rates", {}).items()}
        eng.warehouse_log_median = float(data["warehouse_log_median"])
        eng.address_iqr_cap = float(data["address_iqr_cap"])
        return eng
