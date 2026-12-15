"""Dashboard page: status strip and four tabs over the read role (RESTRUCTURE_PLAN.md 7)."""

import streamlit as st

from churnguard.core.config import SettingsError
from churnguard.core.db import DatabaseUnavailable
from dashboard import queries
from dashboard.logic import fmt_ts
from dashboard.tabs import database, eda, ml, sales

st.title("ChurnGuard")
try:
    db = queries.get_db()
    strip = db.one(
        "SELECT count(*) FILTER (WHERE status = 'completed') AS completed, "
        "count(*) FILTER (WHERE status = 'failed') AS failed, max(completed_at) AS last FROM batch_runs"
    )
except (DatabaseUnavailable, SettingsError) as exc:
    st.error(str(exc))
    st.stop()

production = db.one("SELECT version FROM model_versions WHERE stage = 'production'")
st.caption(
    f"{int(strip['completed']):,} completed runs, {int(strip['failed']):,} failed; last finished "
    f"{fmt_ts(strip['last']) if strip['last'] is not None else 'never'}; "
    f"production model {production['version'] if production else 'none'}"
)
sales_tab, ml_tab, eda_tab, db_tab = st.tabs(["Sales and marketing", "ML engineer", "EDA and features", "Database"])
with sales_tab:
    sales.render(db)
with ml_tab:
    ml.render(db)
with eda_tab:
    eda.render(db)
with db_tab:
    database.render(db)
