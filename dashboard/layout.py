"""UI geometry, timers, row limits and display formats. The only dashboard module allowed numeric literals
(tests/dashboard/test_no_literals.py). No metric, count or result lives here."""

PAGE_TITLE = "ChurnGuard"
POLL_SECONDS = 1.5  # STAGE_PIPELINE_PLAN.md 7.6
WATCHER_TIMEOUT_SECONDS = 10  # 7.4: pending.json older than this means the watcher is not running
PACE_CHOICES = (0.0, 1.0, 2.0, 5.0)
DEFAULT_PACE = 2.0  # slow mode for Run project (decision 3)
RECENT_RUNS = 50
HEARTBEAT_RUNS = 30
TREND_RUNS = 10
TOP_N = 20
ROW_LIMIT = 1000  # Database tab default
ROW_LIMIT_MAX = 10000
SHAP_TOP = 10
SHAP_ROW_HEIGHT = 28  # pixels per SHAP bar, so every feature label has room
CHART_HEIGHT = 260
CONTROL_COLUMNS = 3  # Pipeline run controls: run kind, scenario, pace
MODEL_CARDS = 4  # ML engineer: version, threshold, test-scoreable recall and precision
TENURE_BUCKET = 6  # EDA: tenure segments of 6 months
RULE_DASH = (4, 4)
PROB_FORMAT = "%.3f"
EUR_FORMAT = "%.0f EUR"
PCT_FORMAT = "%.1f %%"
ENCODING = "utf-8"  # text files the dashboard reads (manifests, reports)
PANE_COLUMNS = 3  # Pipeline run grid: three panes per row (STAGE_PIPELINE_PLAN.md 7.3)
PANE_HEIGHT = 380  # pixels; a pane scrolls inside its border
PANE_CHARS = 30  # characters per pane line: at 1280 px (sidebar open) a pane's code is 223 px wide
PANE_FONT_PX = 12  # pane code type: 7.2 px per Source Code Pro character, so 30 x 7.2 = 216 px fits
PANE_PAD_PX = 8  # pane code left padding (Streamlit's default is 16); the right padding is removed
DRAWER_COLUMNS = 3  # drawer: INPUT, WHAT IT DID AND MEASURED, OUTPUT
TS_FORMAT = "%Y-%m-%d %H:%M UTC"  # every timestamp the dashboard prints
MISSING = "\u2014"  # em dash for a missing value (instead of None, nan or NaT)
TABLE_PRECISION = 4  # decimals of a float in a table
P_VALUE_COLUMNS = ("p_value",)  # shown in scientific notation
STYLE_MAX_CELLS = 100_000  # larger tables skip the styler (it is slow); text columns still show the em dash
BAR_LABEL_OFFSET = -6  # pixels: a bar's value label sits just above the bar
