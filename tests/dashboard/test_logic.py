import pandas as pd

from churnguard.core.stage_view import StageView
from dashboard import layout
from dashboard.logic import follow_stage, pick_run, poll_interval, request_notice

RUNS = pd.DataFrame(
    {
        "run_id": ["r3", "r2", "r1"],
        "status": ["completed", "completed", "failed"],
        "run_type": ["scoring", "training", "training"],
    }
)


def test_poll_only_while_running():
    assert poll_interval("running") == layout.POLL_SECONDS
    assert poll_interval("completed") is None and poll_interval(None) is None


def test_poll_while_a_request_waits_for_the_watcher():
    assert poll_interval("completed", pending=True) == layout.POLL_SECONDS
    assert poll_interval(None, pending=True) == layout.POLL_SECONDS


def test_request_notices():
    assert request_notice(None, running=False) is None
    assert request_notice(layout.WATCHER_TIMEOUT_SECONDS + 1, running=False) == (
        "Watcher not responding. Start it: make up"
    )
    assert request_notice(layout.WATCHER_TIMEOUT_SECONDS + 1, running=True) == "Request queued behind the running run"
    assert request_notice(0.5, running=False) == "Requested. Waiting for the watcher to start it."


def test_pick_run():
    assert pick_run({"training": "r2"}, RUNS, running=None) == "r2"
    assert pick_run({}, RUNS, running="r9") == "r9"
    assert pick_run({}, RUNS, running=None) == "r3"
    assert pick_run({"run": "nope"}, RUNS, running=None) == "r3"
    assert pick_run({}, RUNS.iloc[0:0], running=None) is None
    assert pick_run({}, RUNS, running=None, latest_project="r2") == "r2"  # the latest Run project first
    assert pick_run({}, RUNS, running="r9", latest_project="r2") == "r9"  # a running run wins
    assert pick_run({"scoring": "r3"}, RUNS, running=None, latest_project="r2") == "r3"


def test_follow_stage():
    views = [
        StageView("stage0-ingest", 0, "OK", "r"),
        StageView("stage1-data_cleaning", 1, "RUNNING", "r"),
        StageView("stage2-eda", 2, "WAITING", "r"),
    ]
    assert follow_stage({"stage": "stage2-eda"}, views) == "stage2-eda"
    assert follow_stage({}, views) == "stage1-data_cleaning"
    views[1].state = "FAILED"
    assert follow_stage({}, views) == "stage1-data_cleaning"
    views[1].state = "OK"
    assert follow_stage({}, views) == "stage2-eda"


def test_timestamps_read_to_the_minute_in_utc():
    from datetime import UTC, datetime, timedelta, timezone

    from dashboard.logic import fmt_ts

    assert fmt_ts(pd.Timestamp("2026-12-15 00:44:47.778339+00:00")) == "2026-12-15 00:44 UTC"
    assert fmt_ts(datetime(2026, 12, 13, 22, 46, 58, 662000, tzinfo=UTC)) == "2026-12-13 22:46 UTC"
    assert fmt_ts(datetime(2026, 12, 14, 1, 5, tzinfo=timezone(timedelta(hours=2)))) == "2026-12-13 23:05 UTC"
    assert fmt_ts(None) == layout.MISSING and fmt_ts(pd.NaT) == layout.MISSING


def test_p_values_in_scientific_notation():
    from dashboard.logic import fmt_p

    assert fmt_p(9.06e-44) == "9.1e-44" and fmt_p(0.5) == "5.0e-01" and fmt_p(None) == layout.MISSING


def test_tables_show_dashes_minutes_and_scientific_p_values():
    from datetime import UTC, datetime
    from decimal import Decimal

    from dashboard.logic import table

    frame = pd.DataFrame(
        {
            "started_at": [datetime(2026, 12, 15, 0, 44, 47, 778339, tzinfo=UTC), None],
            "p_value": [9.06e-44, None],
            "rows": [954.0, None],
            "psi": [Decimal("0.30920835757832"), None],
            "note": ["ok", None],
        }
    )
    text = table(frame).to_string()
    assert "2026-12-15 00:44 UTC" in text and "9.1e-44" in text and "0.3092" in text
    assert "None" not in text and "nan" not in text and "NaT" not in text and layout.MISSING in text
    assert " 954 " in f" {text} ".replace("\n", " ")


def test_drift_table_puts_the_latest_status_first():
    from dashboard.logic import drift_table

    drift = pd.DataFrame(
        {
            "run_dir": ["runs/a/", "runs/a/", "runs/b/", "runs/b/"],
            "subject": ["tenure_months", "city_tier", "tenure_months", "city_tier"],
            "psi": [0.08, 0.01, 0.25, 0.02],
            "status": ["none", "none", "critical", "none"],
        }
    )
    shown = drift_table(drift)
    assert list(shown.columns) == ["status", "runs/a/", "runs/b/"]
    assert shown.loc["tenure_months", "status"] == "critical" and shown.loc["tenure_months", "runs/b/"] == 0.25
    assert list(shown.index) == ["tenure_months", "city_tier"]  # highest latest PSI first


def test_shap_bars_run_from_the_strongest_feature_down():
    from dashboard.logic import shap_top

    rows = [
        {"feature": "a_feature", "mean_abs_shap": 0.1},
        {"feature": "tenure_months", "mean_abs_shap": 0.9},
        {"feature": "complain", "mean_abs_shap": 0.4},
    ]
    assert shap_top(rows, 2)["feature"].tolist() == ["tenure_months", "complain"]


def test_shap_chart_labels_every_feature():
    """Vega-Lite hides every other label when they would overlap; each bar gets its own row of pixels instead."""
    from dashboard.components.last_training import shap_chart

    top = pd.DataFrame({"feature": [f"feature_{i}" for i in range(layout.SHAP_TOP)], "mean_abs_shap": 0.5})
    spec = shap_chart(top).to_dict()
    assert spec["encoding"]["y"]["axis"]["labelOverlap"] is False
    assert spec["encoding"]["y"]["axis"]["labelLimit"] == 0
    assert spec["height"] == layout.SHAP_TOP * layout.SHAP_ROW_HEIGHT


def test_tenure_segments_are_labelled_ranges_without_empty_ones():
    from dashboard.logic import tenure_segments

    seg = pd.DataFrame({"tenure_from": [48, 0, 6, 36], "churn_rate": [0.0, 0.3065, 0.057, None], "n": [1, 708, 474, 0]})
    out = tenure_segments(seg, 6)
    assert out["segment"].tolist() == ["0–5", "6–11", "48–53"]
    assert out["label"].tolist() == ["30.6% of 708", "5.7% of 474", "0.0% of 1"]
