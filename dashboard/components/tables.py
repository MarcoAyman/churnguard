"""The one way the dashboard draws a table (tests/dashboard/test_tables.py keeps every st.dataframe here)."""

from __future__ import annotations

import pandas as pd
import streamlit as st

from dashboard import layout, logic


def show(frame: pd.DataFrame, target=st, *, styled: bool = True, **kwargs):
    """st.dataframe with an em dash for every missing value. styled runs logic.table (timestamps, p-values,
    decimals); styled=False passes a frame that is already formatted or carries its own column_config formats.
    Streamlit draws a null cell with the dataframe's placeholder ("None" by default) whatever the Styler says, so
    placeholder=MISSING is what turns them into a dash; a number column keeps its nulls and stays numeric, so it
    stays right-aligned. target is st or a column."""
    return target.dataframe(logic.table(frame) if styled else frame, placeholder=layout.MISSING, **kwargs)
