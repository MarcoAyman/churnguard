import pandas as pd

from churnguard.core.config import load_pipeline_config
from churnguard.stages.stage7_monitoring.alerts import drift_alerts, performance_alerts

CFG = load_pipeline_config().section("stage7-monitoring")


def _data(statuses):
    return pd.DataFrame(
        {"feature": [f"f{i}" for i in range(len(statuses))], "psi": [0.15] * len(statuses), "status": statuses}
    )


def _schema(q="none", unseen="none"):
    return [
        {"subject": "file", "metric": "quarantine_rate", "value": 0.045, "status": q},
        {"subject": "preferred_payment_mode", "metric": "unseen_share", "value": 0.03, "status": unseen},
    ]


PRED_OK = {
    "score_psi": {"psi": 0.01, "status": "none"},
    "flagged_share": {"value": 0.13, "ratio": 1.0, "status": "none"},
}


def test_a_quiet_run_raises_nothing():
    assert drift_alerts(_data(["none"] * 18), _schema(), PRED_OK, CFG) == []


def test_each_rule_fires_with_its_level():
    data = _data(["critical", "warning", "warning", "warning"] + ["none"] * 14)
    pred = {
        "score_psi": {"psi": 0.3, "status": "critical"},
        "flagged_share": {"value": 0.3, "ratio": 2.25, "status": "critical"},
    }
    alerts = drift_alerts(data, _schema("warning", "warning"), pred, CFG)
    got = {(a.rule, a.level, a.subject) for a in alerts}
    assert got == {
        ("A3", "warn", "file"),
        ("A4", "critical", "f0"),
        ("A4", "warn", "3 features"),
        ("A5", "warn", "preferred_payment_mode"),
        ("A6", "critical", "score"),
        ("A6", "critical", "flagged_share"),
    }
    a4 = next(a for a in alerts if a.rule == "A4" and a.level == "critical")
    assert a4.message == "A4 critical: f0 PSI 0.150 > 0.2"


def test_two_warning_features_raise_no_a4():
    assert drift_alerts(_data(["warning", "warning"] + ["none"] * 16), _schema(), PRED_OK, CFG) == []


def test_a7_only_with_enough_churners_and_says_retrain():
    rows = [
        {"cohort": "runs/a/", "metric": "recall", "value": 0.45, "reference_value": 0.72, "status": "critical"},
        {"cohort": "runs/a/", "metric": "precision", "value": 0.48, "reference_value": 0.5, "status": "none"},
        {"cohort": "runs/b/", "metric": "recall", "value": 0.1, "reference_value": 0.72, "status": "insufficient_data"},
    ]
    alerts = performance_alerts(rows)
    assert len(alerts) == 1 and alerts[0].rule == "A7" and alerts[0].level == "critical"
    assert alerts[0].message.endswith("retrain suggested")
