"""Feature dictionary: one plain-English line per model input. Descriptions follow the formulas in engineer.py."""

from __future__ import annotations

from collections.abc import Sequence

import pandas as pd

from churnguard.stages.stage3_feature_engineering.engineer import ENGINEERED_FEATURES

ENGINEERED_DESCRIPTIONS: dict[str, str] = {
    "complain_risk": "train churn rate of the customer's complain value (target encoding)",
    "order_cat_risk": "train churn rate of the preferred order category (target encoding)",
    "marital_risk": "train churn rate of the marital status (target encoding)",
    "discount_dependency_ratio": "coupons used per order: coupons / (orders + 1e-6) (financial stress)",
    "cashback_per_order": "cashback amount per order: cashback / (orders + 1e-6) (financial stress)",
    "order_value_declining_flag": "1 when the order amount hike from last year is negative (financial stress)",
    "platform_embeddedness_score": (
        "0.4 x addresses (capped at the train IQR cap) + 0.6 x registered devices (service dependency)"
    ),
    "is_cod_user": "1 when the preferred payment mode is cash on delivery (service dependency)",
    "address_per_tenure_ratio": "addresses per month of tenure: addresses / (tenure + 1), uncapped (service)",
    "recency_risk_score": "days since the last order per month of tenure: days / (tenure + 1) (engagement decay)",
    "order_frequency_normalized": "orders per month of tenure: orders / (tenure + 1) (engagement decay)",
    "app_engagement_tier": "hours on the app in tiers: 0 up to 1 h, 1 above 1 to 3 h, 2 above 3 h (engagement decay)",
    "tenure_segment": "tenure band: 0 new (up to 6 months), 1 growing (above 6 to 24), 2 loyal (contract risk)",
    "is_new_customer": "1 when tenure is at most the new-customer cutoff of 6 months (contract risk)",
    "silent_dissatisfaction_flag": "1 when satisfaction is 3 or lower and there is no complaint (contract risk)",
    "complaint_satisfaction_interaction": "complaint (0 or 1) times (6 minus the satisfaction score) (contract risk)",
    "warehouse_distance_risk": (
        "1 when log1p of the warehouse distance is above the train median of log1p distance (contract risk)"
    ),
}

ENGINEERED_SOURCES: dict[str, tuple[str, ...]] = {
    "complain_risk": ("complain",),
    "order_cat_risk": ("preferred_order_cat",),
    "marital_risk": ("marital_status",),
    "discount_dependency_ratio": ("coupon_used", "order_count"),
    "cashback_per_order": ("cashback_amount", "order_count"),
    "order_value_declining_flag": ("order_amount_hike_from_last_year",),
    "platform_embeddedness_score": ("number_of_address", "number_of_device_registered"),
    "is_cod_user": ("preferred_payment_mode",),
    "address_per_tenure_ratio": ("number_of_address", "tenure_months"),
    "recency_risk_score": ("day_since_last_order", "tenure_months"),
    "order_frequency_normalized": ("order_count", "tenure_months"),
    "app_engagement_tier": ("hour_spend_on_app",),
    "tenure_segment": ("tenure_months",),
    "is_new_customer": ("tenure_months",),
    "silent_dissatisfaction_flag": ("satisfaction_score", "complain"),
    "complaint_satisfaction_interaction": ("complain", "satisfaction_score"),
    "warehouse_distance_risk": ("warehouse_to_home",),
}


def feature_dictionary(
    names: Sequence[str], sources: Sequence[str], passthrough: Sequence[str] = ("city_tier",)
) -> pd.DataFrame:
    """Columns feature, source, kind ('raw_numeric', 'engineered', 'one_hot', 'passthrough'), description."""
    rows = []
    for name, source in zip(names, sources, strict=True):
        if name in ENGINEERED_FEATURES:
            kind, text = "engineered", ENGINEERED_DESCRIPTIONS[name]
        elif name in passthrough:
            kind, text = (
                "passthrough",
                f"{name} as given (an ordered tier), standard scaled with the train mean and std",
            )
        elif name != source and name.startswith(f"{source}_"):
            kind, text = "one_hot", f"1 when {source} is {name[len(source) + 1 :]}, else 0"
        else:
            kind, text = "raw_numeric", f"raw {name}, train median imputed where needed, standard scaled"
        rows.append({"feature": name, "source": source, "kind": kind, "description": text})
    return pd.DataFrame(rows, columns=["feature", "source", "kind", "description"])
