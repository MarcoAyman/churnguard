"""Who to call, why, and with which offer (STAGE_PIPELINE_PLAN.md 5.8). Reads the views; never writes tables."""

from __future__ import annotations

import pandas as pd

from churnguard.core.offers import OfferBook

TOP20_COLUMNS = (
    "rank",
    "customer_id",
    "probability",
    "tier",
    "reason_1",
    "reason_2",
    "reason_3",
    "rule_id",
    "action",
    "channel",
    "owner",
    "expected_loss_eur",
)
RISK_COLUMNS = "customer_id, churn_probability, risk_tier::text AS risk_tier, shap_top_reasons, as_of_date"
OFFER_FIELDS = ("rule_id", "action", "channel", "owner", "cost_eur")


def _frame(conn, sql: str, params: tuple = ()) -> pd.DataFrame:
    cur = conn.execute(sql, params)
    return pd.DataFrame(cur.fetchall(), columns=[d.name for d in cur.description])


def top20(conn) -> pd.DataFrame:
    return _frame(conn, f"SELECT rank, {RISK_COLUMNS} FROM v_top_at_risk ORDER BY rank")


def call_list(conn) -> pd.DataFrame:
    frame = _frame(
        conn,
        f"SELECT {RISK_COLUMNS} FROM v_customer_latest_risk WHERE risk_tier IN ('HIGH', 'MEDIUM') "
        "ORDER BY churn_probability DESC, customer_id",
    )
    frame.insert(0, "rank", range(1, len(frame) + 1))
    return frame


def onboarding(conn) -> pd.DataFrame:
    return _frame(
        conn,
        "SELECT customer_id, tenure_months, features_as_of FROM v_customer_latest_risk "
        "WHERE risk_tier = 'ONBOARDING' ORDER BY customer_id",
    )


def with_offers(frame: pd.DataFrame, book: OfferBook, loss_eur: float) -> pd.DataFrame:
    out = frame.rename(columns={"churn_probability": "probability", "risk_tier": "tier"}).copy()
    reasons = list(out["shap_top_reasons"])
    for i in range(3):
        out[f"reason_{i + 1}"] = [r[i]["label"] if len(r) > i else "" for r in reasons]
    offers = [book.match(t, r) for t, r in zip(out["tier"], reasons, strict=True)]
    for col in OFFER_FIELDS:
        out[col] = [getattr(o, col) if o else None for o in offers]
    out["expected_loss_eur"] = (out["probability"].astype(float) * loss_eur).round(2)
    return out


COST_BASIS = "assumption, config/offers.yaml"


def campaign_sizes(frame: pd.DataFrame) -> pd.DataFrame:
    grouped = frame.groupby(["rule_id", "action"], as_index=False).agg(
        customers=("customer_id", "size"), total_offer_cost_eur=("cost_eur", "sum")
    )
    grouped["customers"] = grouped["customers"].astype(int)
    grouped["total_offer_cost_eur"] = grouped["total_offer_cost_eur"].astype(float)
    grouped["cost_basis"] = COST_BASIS  # offer costs are config values, not measured spend
    return grouped.sort_values("rule_id").reset_index(drop=True)


def onboarding_list(frame: pd.DataFrame, book: OfferBook) -> pd.DataFrame:
    offer = book.match("ONBOARDING", [])
    out = frame.copy()
    out["rule_id"] = offer.rule_id if offer else None
    out["action"] = offer.action if offer else None
    out["owner"] = offer.owner if offer else None
    return out
