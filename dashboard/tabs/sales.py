"""Sales and marketing tab (RESTRUCTURE_PLAN.md 7.2; the campaign-size and segment panels are cut). Offers are
chosen live from config/offers.yaml; expected loss is labelled an assumption from config."""

from __future__ import annotations

import streamlit as st

from churnguard.core.config import load_pipeline_config
from churnguard.core.offers import OfferBook
from churnguard.stages.stage8_reporting.lists import with_offers
from dashboard import layout
from dashboard.components import tables

TIERS = ("HIGH", "MEDIUM", "LOW", "ONBOARDING")
RISK_SQL = (
    "SELECT customer_id, churn_probability, risk_tier::text AS risk_tier, shap_top_reasons, as_of_date, "
    "prediction_id FROM v_customer_latest_risk"
)
TOP_COLUMNS = [
    "rank",
    "customer_id",
    "probability",
    "tier",
    "reason_1",
    "reason_2",
    "reason_3",
    "rule_id",
    "action",
    "owner",
    "expected_loss_eur",
]


def render(db) -> None:
    risk = db.frame(RISK_SQL)
    scored = risk[risk["prediction_id"].notna()]
    if scored.empty:
        st.info("No scoring run yet. Start one from the Pipeline run page.")
        return
    counts = risk["risk_tier"].value_counts()
    cols = st.columns(len(TIERS) + 1)
    cols[0].metric("Customers scored", f"{len(scored):,}")
    for col, tier in zip(cols[1:], TIERS, strict=True):
        col.metric(tier, f"{int(counts.get(tier, 0)):,}")
    st.caption(f"Share HIGH {counts.get('HIGH', 0) / len(scored):.1%}; last scored {scored['as_of_date'].max()}")
    loss = float(load_pipeline_config().section("stage8-reporting")["expected_loss_eur"])
    book = OfferBook.load()

    st.subheader("Who to call first")
    top = db.frame(
        "SELECT rank, customer_id, churn_probability, risk_tier::text AS risk_tier, shap_top_reasons "
        "FROM v_top_at_risk ORDER BY rank"
    )
    table = with_offers(top, book, loss)
    tables.show(
        table[TOP_COLUMNS],
        styled=False,
        width="stretch",
        hide_index=True,
        column_config={
            "probability": st.column_config.NumberColumn(format=layout.PROB_FORMAT),
            "expected_loss_eur": st.column_config.NumberColumn(format=layout.EUR_FORMAT),
        },
    )
    st.caption(f"Expected loss = probability x {loss:g} EUR, an assumption from config/pipeline.yaml.")

    st.subheader("New customers")
    onboarding = risk[risk["risk_tier"] == "ONBOARDING"][["customer_id", "as_of_date"]]
    rate = db.one(
        "SELECT avg(churned::int)::float AS rate, count(*) AS n FROM training_rows WHERE tenure_months = %s "
        "AND dataset_sha256 = (SELECT data_source_sha256 FROM model_versions WHERE stage = 'production')",
        (0,),
    )
    playbook = book.match("ONBOARDING", [])
    play = f"{playbook.rule_id}: {playbook.action}." if playbook else "No onboarding rule in config/offers.yaml."
    if rate and rate["n"]:
        play += (
            f" In the training data, customers in their first month (tenure zero) churned at {rate['rate']:.1%} "
            f"({int(rate['n']):,} rows)."
        )
    st.caption(play)
    tables.show(onboarding, width="stretch", hide_index=True)

    st.subheader("Trend")
    trend = db.frame("SELECT completed_at, share_high, drift_alert FROM v_churn_trend ORDER BY completed_at")
    st.line_chart(trend, x="completed_at", y="share_high", height=layout.CHART_HEIGHT)
    calls = with_offers(
        db.frame(RISK_SQL + " WHERE risk_tier IN ('HIGH', 'MEDIUM') ORDER BY churn_probability DESC"), book, loss
    )
    st.download_button(
        "Download the call list (CSV)",
        calls.drop(columns=["shap_top_reasons"]).to_csv(index=False),
        file_name="call_list.csv",
    )
