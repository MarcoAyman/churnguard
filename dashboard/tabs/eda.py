"""EDA and features tab (RESTRUCTURE_PLAN.md 7.4) from feature_stats and training_rows of the dataset in use."""

from __future__ import annotations

import altair as alt
import streamlit as st

from churnguard.core.config import load_model_config
from dashboard import layout, logic
from dashboard.components import tables

STATS_SQL = (
    "SELECT feature, kind, test, statistic, p_value, effect_size_name, effect_size, effect_band, decision, "
    "decision_reason, narrative FROM feature_stats WHERE dataset_sha256 = "
    "(SELECT dataset_sha256 FROM feature_stats ORDER BY computed_at DESC LIMIT %s) "
    "ORDER BY effect_size DESC NULLS LAST"
)
SEGMENT_SQL = (
    "SELECT (floor(tenure_months / %s) * %s)::int AS tenure_from, avg(churned::int)::float AS churn_rate, "
    "count(*) AS n FROM training_rows WHERE tenure_months IS NOT NULL AND dataset_sha256 = "
    "(SELECT dataset_sha256 FROM feature_stats ORDER BY computed_at DESC LIMIT %s) "
    "GROUP BY tenure_from ORDER BY tenure_from"
)


def render(db) -> None:
    stats = db.frame(STATS_SQL, (1,))
    if stats.empty:
        st.info("No EDA yet. Run a training run from the Pipeline run page.")
        return
    st.subheader("Feature decisions")
    tables.show(stats, width="stretch", hide_index=True)

    rule = float(load_model_config().section("stage3-feature_engineering")["target_encode_min_cramers_v"])
    st.subheader("Encoding rule")
    cats = stats[stats["effect_size_name"] == "cramers_v"].astype({"effect_size": float})
    bars = alt.Chart(cats).mark_bar().encode(x="effect_size:Q", y=alt.Y("feature:N", sort="-x"))
    line = alt.Chart(cats.head(1).assign(rule=rule)).mark_rule(strokeDash=list(layout.RULE_DASH)).encode(x="rule:Q")
    st.altair_chart((bars + line).properties(height=layout.CHART_HEIGHT), width="stretch")
    st.caption(f"Target-encode when Cramer's V >= {rule:g} (config/model.yaml).")

    st.subheader("Churn rate by tenure segment")
    seg = logic.tenure_segments(
        db.frame(SEGMENT_SQL, (layout.TENURE_BUCKET, layout.TENURE_BUCKET, 1)), layout.TENURE_BUCKET
    )
    base = alt.Chart(seg).encode(
        x=alt.X("segment:N", sort=list(seg["segment"]), title="tenure (months)", axis=alt.Axis(labelAngle=0)),
        y=alt.Y("churn_rate:Q", title="churn rate", axis=alt.Axis(format="%")),
    )
    bars = base.mark_bar().encode(tooltip=["segment", "churn_rate", "n"])
    labels = base.mark_text(dy=layout.BAR_LABEL_OFFSET).encode(text="label:N")
    st.altair_chart((bars + labels).properties(height=layout.CHART_HEIGHT), width="stretch")
    st.caption(
        f"Training rows of the dataset in use, in tenure segments of {layout.TENURE_BUCKET} months; only segments "
        "that hold rows are shown."
    )
