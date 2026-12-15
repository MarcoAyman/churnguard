"""Dashboard page: four tabs over the read role (RESTRUCTURE_PLAN.md 7)."""

import streamlit as st

from churnguard.core.config import SettingsError
from churnguard.core.db import DatabaseUnavailable
from dashboard import queries
from dashboard.tabs import ml, sales

st.title("ChurnGuard")
try:
    db = queries.get_db()
    db.one("SELECT count(*) AS n FROM batch_runs")
except (DatabaseUnavailable, SettingsError) as exc:
    st.error(str(exc))
    st.stop()

sales_tab, ml_tab, eda_tab, db_tab = st.tabs(["Sales and marketing", "ML engineer", "EDA and features", "Database"])
with sales_tab:
    sales.render(db)
with ml_tab:
    ml.render(db)
with eda_tab:
    st.caption("EDA and features: Task F7.")
with db_tab:
    st.caption("Database: Task F7.")
