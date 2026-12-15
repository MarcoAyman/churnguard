"""Database tab (RESTRUCTURE_PLAN.md 7.5): any of the 10 tables or 6 views, read role, row limit, run filter.
The object name in the SQL comes only from the fixed OBJECTS list, so the composed SQL cannot be injected."""

from __future__ import annotations

import pandas as pd
import streamlit as st
from psycopg import sql

from churnguard.core.db import PROJECT_TABLES
from dashboard import layout
from dashboard.components import tables

VIEWS = (
    "v_customer_ml_features",
    "v_customer_latest_risk",
    "v_top_at_risk",
    "v_churn_trend",
    "v_cohort_performance",
    "v_prediction_lineage",
)
OBJECTS = sorted(PROJECT_TABLES) + list(VIEWS)


def displayable(rows: pd.DataFrame, columns: pd.DataFrame) -> pd.DataFrame:
    """uuid columns as text: Arrow cannot type uuid.UUID objects."""
    out = rows.copy()
    for name in columns.loc[columns["data_type"] == "uuid", "column_name"]:
        if name in out.columns:
            out[name] = out[name].map(lambda v: None if v is None else str(v)).astype(object)
    return out


def render(db) -> None:
    name = st.selectbox("Table or view", OBJECTS, key="db_object")
    limit = int(
        st.number_input(
            "Row limit", min_value=1, max_value=layout.ROW_LIMIT_MAX, value=layout.ROW_LIMIT, key="db_limit"
        )
    )
    columns = db.frame(
        "SELECT column_name, data_type FROM information_schema.columns WHERE table_schema = %s "
        "AND table_name = %s ORDER BY ordinal_position",
        ("public", name),
    )
    run = None
    if "batch_run_id" in set(columns["column_name"]):
        runs = db.frame("SELECT batch_run_id::text, run_dir FROM batch_runs ORDER BY started_at DESC")
        run = st.selectbox("Run", ["all", *runs["batch_run_id"]], key="db_run")
    where = sql.SQL("") if run in (None, "all") else sql.SQL(" WHERE batch_run_id = %s")
    filters = () if run in (None, "all") else (run,)
    table = sql.Identifier(name)
    total = db.one(sql.SQL("SELECT count(*) AS n FROM {}{}").format(table, where), filters or None)["n"]
    st.caption(f"{int(total):,} rows; showing up to {limit:,}")
    rows = db.frame(sql.SQL("SELECT * FROM {}{} LIMIT %s").format(table, where), (*filters, limit))
    tables.show(displayable(rows, columns), width="stretch")
    tables.show(columns, styled=False, width="stretch", hide_index=True)
