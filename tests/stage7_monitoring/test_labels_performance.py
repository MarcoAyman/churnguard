from datetime import date

import numpy as np
import pandas as pd
import pytest

from churnguard.core.config import load_pipeline_config
from churnguard.core.contract.outcomes import OUTCOME_COLUMNS, validate_outcomes
from churnguard.stages.stage7_monitoring.labels import window_for
from churnguard.stages.stage7_monitoring.performance import cohort_metrics, grade

PERF = load_pipeline_config().section("stage7-monitoring")["performance"]


def test_outcome_contract():
    raw = pd.DataFrame(
        {
            "customer_id": ["A-1", "A-2", "bad id", "A-4"],
            "churn_date": ["2027-01-30", "", "", "not a date"],
            "observed_through": ["2027-02-18"] * 4,
        }
    )
    result = validate_outcomes(raw)
    assert OUTCOME_COLUMNS == ("customer_id", "churn_date", "observed_through")
    assert result.valid["customer_id"].tolist() == ["A-1", "A-2"]
    assert result.valid["churn_date"].tolist() == [date(2027, 1, 30), None]
    assert result.valid["observed_through"].tolist() == [date(2027, 2, 18)] * 2
    assert result.valid["row_number"].tolist() == [2, 3]
    assert result.quarantined["row_number"].tolist() == [4, 5]
    assert result.quarantined["failed_checks"].iloc[0] == [
        {"column": "customer_id", "check": "id_pattern", "value": "bad id"}
    ]
    assert result.missing == []
    assert validate_outcomes(raw.drop(columns=["observed_through"])).missing == ["observed_through"]


def test_window_rules():
    linked = window_for(
        prediction_as_of=date(2027, 1, 19),
        observed_through=date(2027, 2, 18),
        window_days=30,
        churn_date=date(2027, 1, 30),
    )
    assert linked == (date(2027, 1, 19), date(2027, 2, 18), True, date(2027, 1, 30))
    later = window_for(
        prediction_as_of=date(2027, 1, 19),
        observed_through=date(2027, 2, 18),
        window_days=30,
        churn_date=date(2027, 3, 1),
    )
    assert later == (date(2027, 1, 19), date(2027, 2, 18), False, None)
    unlinked = window_for(prediction_as_of=None, observed_through=date(2027, 2, 18), window_days=30, churn_date=None)
    assert unlinked == (date(2027, 1, 19), date(2027, 2, 18), False, None)


def test_cohort_metrics_and_grades():
    y = np.array([1, 1, 1, 0, 0, 0, 0, 0])
    p = np.array([0.9, 0.8, 0.1, 0.7, 0.2, 0.1, 0.1, 0.1])
    m = cohort_metrics(y, p, threshold=0.5, cost_fn=150.0, cost_fp=15.0)
    assert (m["n_labelled"], m["n_churned"], m["tp"], m["fp"], m["fn"], m["tn"]) == (8, 3, 2, 1, 1, 4)
    assert m["recall"] == pytest.approx(2 / 3) and m["precision"] == pytest.approx(2 / 3)
    assert m["business_cost_eur"] == 165.0 and 0 < m["auc_roc"] <= 1 and m["brier"] > 0
    assert cohort_metrics(np.zeros(4), np.full(4, 0.1), 0.5, 150.0, 15.0)["auc_roc"] is None
    grades = grade(m, {"recall": 0.72, "precision": 0.5}, PERF)
    assert grades == {"recall": "insufficient_data", "precision": "insufficient_data"}
    big = {**m, "n_churned": 40, "recall": 0.45, "precision": 0.55}
    assert grade(big, {"recall": 0.72, "precision": 0.5}, PERF) == {"recall": "critical", "precision": "none"}
