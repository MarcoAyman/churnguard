"""Feature dictionary (design 5.3): the 17 engineered features with family, formula, source columns, fitted parameter
and business reason. Formulas follow engineer.py; every number in them comes from the config or the fitted engineer."""

from __future__ import annotations

import numpy as np
import pandas as pd

from churnguard.stages.stage3_feature_engineering.engineer import ENGINEERED_FEATURES, FeatureEngineer

FAMILIES: dict[str, str] = {
    "complain_risk": "target encoded",
    "order_cat_risk": "target encoded",
    "marital_risk": "target encoded",
    "discount_dependency_ratio": "financial stress",
    "cashback_per_order": "financial stress",
    "order_value_declining_flag": "financial stress",
    "platform_embeddedness_score": "service dependency",
    "is_cod_user": "service dependency",
    "address_per_tenure_ratio": "service dependency",
    "recency_risk_score": "engagement decay",
    "order_frequency_normalized": "engagement decay",
    "app_engagement_tier": "engagement decay",
    "tenure_segment": "contract risk",
    "is_new_customer": "contract risk",
    "silent_dissatisfaction_flag": "contract risk",
    "complaint_satisfaction_interaction": "contract risk",
    "warehouse_distance_risk": "contract risk",
}

BUSINESS_REASONS: dict[str, str] = {
    "complain_risk": "a customer who complained churns far more often",
    "order_cat_risk": "some order categories (Mobile) churn far more than others (Grocery)",
    "marital_risk": "single customers churn more than married ones",
    "discount_dependency_ratio": "a customer who mostly buys with coupons may leave when the coupons stop",
    "cashback_per_order": "high cashback per order can mean a deal hunter with little loyalty",
    "order_value_declining_flag": "shrinking order values can announce a customer drifting away",
    "platform_embeddedness_score": "more saved addresses and devices make leaving more costly",
    "is_cod_user": "cash-on-delivery payers commit less and churn more",
    "address_per_tenure_ratio": "many addresses in a short tenure points to an unsettled customer",
    "recency_risk_score": "a long silence relative to tenure is an early churn signal",
    "order_frequency_normalized": "few orders per month of tenure means a weak habit",
    "app_engagement_tier": "time on the app measures engagement",
    "tenure_segment": "new customers churn the most, loyal ones almost never",
    "is_new_customer": "the first months decide whether a customer stays",
    "silent_dissatisfaction_flag": "unhappy customers who never complain leave without warning",
    "complaint_satisfaction_interaction": "a complaint from a very unhappy customer is the strongest warning",
    "warehouse_distance_risk": "long delivery distances mean slower deliveries",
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


COLUMNS = ["feature", "family", "formula", "source_columns", "fitted_parameter", "business_reason"]


def _rates(rates: dict) -> str:
    return ", ".join(f"{k} = {v:.4f}" for k, v in sorted(rates.items(), key=lambda kv: str(kv[0])))


def feature_dictionary(engineer: FeatureEngineer) -> pd.DataFrame:
    """The 17 engineered features (design 5.3): feature, family, formula, source_columns, fitted_parameter (the
    value learned on train, or 'none'), business_reason. Cutoffs come from the engineer's spec (config), fitted
    values from the fitted engineer; the full-precision values are in fitted_transforms.json."""
    spec, eps = engineer.spec, engineer.EPS
    enc = {dst: src for src, dst in spec.target_encoded.items()}
    legacy = float(np.mean(list(engineer.target_rates["complain"].values())))  # bundles saved before v3.0.0
    _, low, high = spec.app_bins
    new, growing = spec.tenure_new_cutoff, spec.tenure_growing_cutoff
    formulas = {
        "discount_dependency_ratio": f"coupon_used / (order_count + {eps:g})",
        "cashback_per_order": f"cashback_amount / (order_count + {eps:g})",
        "order_value_declining_flag": "order_amount_hike_from_last_year < 0",
        "platform_embeddedness_score": "0.4 x min(number_of_address, IQR cap) + 0.6 x number_of_device_registered",
        "is_cod_user": "preferred_payment_mode = COD",
        "address_per_tenure_ratio": "number_of_address / (tenure_months + 1)",
        "recency_risk_score": "day_since_last_order / (tenure_months + 1)",
        "order_frequency_normalized": "order_count / (tenure_months + 1)",
        "app_engagement_tier": f"hour_spend_on_app <= {low:g}, {low:g} to {high:g}, > {high:g} gives 0, 1, 2",
        "tenure_segment": f"tenure_months 0 to {new:g}, {new:g} to {growing:g}, {growing:g}+ gives 0, 1, 2",
        "is_new_customer": f"tenure_months <= {spec.is_new_cutoff:g}",
        "silent_dissatisfaction_flag": (
            f"satisfaction_score <= {spec.satisfaction_dissatisfied_threshold:g} and complain = 0"
        ),
        "complaint_satisfaction_interaction": "complain x (6 - satisfaction_score)",
        "warehouse_distance_risk": "log1p(warehouse_to_home) > train median of log1p(warehouse_to_home)",
    }
    fitted = {
        "platform_embeddedness_score": f"address IQR cap Q3 + 1.5 IQR = {engineer.address_iqr_cap:g}",
        "warehouse_distance_risk": (
            f"log1p median {engineer.warehouse_log_median:.4f} (= log1p {np.expm1(engineer.warehouse_log_median):g})"
        ),
    }
    rows = []
    for f in ENGINEERED_FEATURES:
        if f in enc:
            formula = f"train churn rate of the customer's {enc[f]} level"
            if enc[f] in engineer.fallback_rates:
                unseen = f"{engineer.fallback_rates[enc[f]]:.4f} (the column's own train churn rate)"
            else:
                unseen = f"{legacy:.4f} (mean of the complain rates)"
            param = f"{_rates(engineer.target_rates[enc[f]])}; unseen levels {unseen}"
        else:
            formula, param = formulas[f], fitted.get(f, "none")
        rows.append((f, FAMILIES[f], formula, ", ".join(ENGINEERED_SOURCES[f]), param, BUSINESS_REASONS[f]))
    return pd.DataFrame(rows, columns=COLUMNS)
