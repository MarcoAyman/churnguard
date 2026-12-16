import numpy as np
import pytest

from churnguard.stages.stage4_training.policy import (
    METRIC_KEYS,
    MetricSet,
    ThresholdSelector,
    medium_floor,
    next_version,
    threshold_curve,
)

COST = {"false_negative": 150, "false_positive": 15}
LEGACY = {"false_negative": 5, "false_positive": 1}


def _data(seed=0, n=400):
    rng = np.random.default_rng(seed)
    y = (rng.random(n) < 0.2).astype(int)
    proba = np.clip(0.55 * y + rng.normal(0.25, 0.15, n), 0.001, 0.999)
    return y, proba


def test_threshold_meets_recall_and_precision_when_possible():
    y, p = _data()
    choice = ThresholdSelector(recall_target=0.80, precision_floor=0.60).select(y, p)
    pred = p >= choice.threshold
    recall, precision = pred[y == 1].mean(), y[pred].mean()
    assert choice.method == "recall_target_and_precision_floor"
    assert recall >= 0.80 and precision >= 0.60 and 0 < choice.threshold < 1


def test_fallback_methods():
    sel = ThresholdSelector(recall_target=0.99, precision_floor=0.95)
    y = np.array([1, 0, 0, 0, 0, 1, 1, 1])
    p = np.array([0.9, 0.8, 0.7, 0.6, 0.5, 0.3, 0.2, 0.1])
    choice = sel.select(y, p)
    assert (choice.method, choice.threshold, choice.met_target) == ("precision_floor_only", 0.9, False)
    none = sel.select(np.array([0, 0, 1, 1]), np.array([0.9, 0.8, 0.2, 0.1]))
    assert (none.method, none.threshold) == ("default_0.5", 0.5)


def test_metric_set_keys_and_costs():
    y = np.array([1, 1, 1, 0, 0, 0, 0, 0])
    p = np.array([0.9, 0.8, 0.1, 0.7, 0.2, 0.1, 0.1, 0.05])
    m = MetricSet.compute("val", y, p, 0.5, COST, LEGACY)
    assert list(m) == METRIC_KEYS
    assert (m["true_positives"], m["false_positives"], m["false_negatives"], m["true_negatives"]) == (2, 1, 1, 4)
    assert (m["cost_eur"], m["business_cost_score"], m["flagged"]) == (165, 6, 3)
    assert m["recall"] == pytest.approx(2 / 3) and m["precision"] == pytest.approx(2 / 3)
    assert m["n_samples"] == 8 and m["n_churned"] == 3 and m["set"] == "val"


def test_curve_and_medium_floor():
    y, p = _data()
    curve = threshold_curve(y, p, COST, LEGACY)
    assert list(curve.columns) == ["threshold", "precision", "recall", "flagged", "cost_150_15", "cost_5_1"]
    assert curve["threshold"].is_monotonic_increasing
    for row in curve.iloc[[0, len(curve) // 2, -1]].itertuples(index=False):
        m = MetricSet.compute("val", y, p, row.threshold, COST, LEGACY)
        assert (row.flagged, row.cost_150_15, row.cost_5_1) == (m["flagged"], m["cost_eur"], m["business_cost_score"])
    assert medium_floor(0.38017091155052185, 0.15, 0.05) == pytest.approx(0.23017091155052186, abs=1e-15)
    assert medium_floor(0.12, 0.15, 0.05) == 0.05


def test_next_version():
    assert next_version("v2.0.0", [], tune=False) == "v2.0.0"
    assert next_version("v2.0.0", ["v2.0.0"], tune=False) == "v2.0.0"
    assert next_version("v2.0.0", ["v2.0.0"], tune=True) == "v2.1.0"
    assert next_version("v2.0.0", ["v2.0.0", "v2.1.0", "v1.0.0"], tune=True) == "v2.2.0"
