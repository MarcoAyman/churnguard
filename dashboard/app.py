"""ChurnGuard dashboard: two pages (STAGE_PIPELINE_PLAN.md 7.1). Run with: streamlit run dashboard/app.py"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import streamlit as st

from dashboard import layout

st.set_page_config(page_title=layout.PAGE_TITLE, layout="wide")
st.navigation(
    [
        st.Page("pages/dashboard.py", title="Dashboard", default=True),
        st.Page("pages/pipeline_run.py", title="Pipeline run", url_path="pipeline_run"),
    ]
).run()
