import numpy as np
import pandas as pd
import pytest

from churnguard.core.config import load_pipeline_config
from churnguard.stages.stage7_monitoring.prediction_drift import prediction_drift, reference_flagged_share
from churnguard.stages.stage7_monitoring.schema_drift import schema_drift

CFG = load_pipeline_config().section("stage7-monitoring")


def test_schema_rows():
    report = {
        "rows_received": 1000,
        "rows_quarantined": 45,
        "extra_columns": ["Order_Count"],
        "unseen_levels": {"preferred_payment_mode": {"BNPL": 30}},
    }
    profile = {"columns": {"warehouse_to_home": {"null_share": 0.05}, "coupon_used": {"null_share": 0.0}}}
    frame = pd.DataFrame({"warehouse_to_home": [np.nan] * 30 + [1.0] * 70, "coupon_used": [1.0] * 100})
    rows = {
        (r["subject"], r["metric"]): r
        for r in schema_drift(report, profile, frame, ["warehouse_to_home", "coupon_used"], CFG)
    }
    q = rows[("file", "quarantine_rate")]
    assert q["value"] == 0.045 and q["status"] == "warning" and q["monitor"] == "schema_drift"
    assert rows[("file", "column_added")]["value"] == 1 and rows[("file", "column_added")]["status"] == "warning"
    assert rows[("file", "column_missing")]["value"] == 0 and rows[("file", "column_missing")]["status"] == "none"
    assert rows[("preferred_payment_mode", "unseen_share")]["value"] == 0.03
    assert rows[("preferred_payment_mode", "unseen_share")]["status"] == "warning"
    assert rows[("gender", "unseen_share")]["status"] == "none"
    w = rows[("warehouse_to_home", "missing_rate")]
    assert (w["value"], w["reference_value"], w["status"]) == (0.3, 0.05, "critical")
    assert rows[("coupon_used", "missing_rate")]["status"] == "none"
    assert len(rows) == 3 + 5 + 2


def test_prediction_drift_reads_the_reference_from_the_score_profile():
    profile = {
        "columns": {
            "__score__": {
                "kind": "numeric",
                "edges": [0.1, 0.26],
                "shares": [0.6, 0.27, 0.13],
                "null_share": 0.0,
                "flagged_share": 35 / 263,
            }
        }
    }
    assert reference_flagged_share(profile) == pytest.approx(35 / 263)
    probs = np.array([0.05] * 300 + [0.5] * 100)
    out = prediction_drift(profile, probs, high_count=100, scored=400, cfg=CFG)
    assert out["flagged_share"]["value"] == 0.25 and out["flagged_share"]["status"] == "warning"
    assert out["flagged_share"]["ratio"] == pytest.approx(0.25 / (35 / 263))
    assert out["score_psi"]["status"] == "critical" and out["score_psi"]["n_rows"] == 400
    assert out["mean_probability"] == {"value": pytest.approx(0.1625), "reference": None, "status": "none"}


def test_prediction_drift_with_nothing_scored():
    score = {"kind": "numeric", "edges": [0.1], "shares": [0.5, 0.5], "null_share": 0, "flagged_share": 0.13}
    out = prediction_drift({"columns": {"__score__": score}}, np.array([]), high_count=0, scored=0, cfg=CFG)
    assert out["flagged_share"]["status"] == "insufficient_data" and out["mean_probability"]["value"] is None
    assert out["score_psi"]["status"] == "insufficient_data"
