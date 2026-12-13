import math

import numpy as np
import pandas as pd
import pytest

from churnguard.core.config import load_pipeline_config
from churnguard.stages.stage7_monitoring.bands import (
    drop_band,
    missing_band,
    psi_band,
    rate_band,
    ratio_band,
    unseen_band,
    worst,
)
from churnguard.stages.stage7_monitoring.drift import data_drift, psi, shares

CFG = load_pipeline_config().section("stage7-monitoring")


@pytest.mark.parametrize(
    "value,n,status",
    [
        (0.0999, 400, "none"),
        (0.10, 400, "warning"),
        (0.20, 400, "warning"),
        (0.2001, 400, "critical"),
        (0.9, 299, "insufficient_data"),
    ],
)
def test_psi_band_edges(value, n, status):
    assert psi_band(value, n, CFG) == status


def test_the_other_bands():
    q = CFG["quarantine_rate"]
    assert [rate_band(v, q["warning"], q["critical"]) for v in (0.0199, 0.02, 0.10, 0.1001)] == [
        "none",
        "warning",
        "warning",
        "critical",
    ]
    assert [unseen_band(v, CFG["unseen_share"]["critical"]) for v in (0.0, 0.03, 0.05, 0.051)] == [
        "none",
        "warning",
        "warning",
        "critical",
    ]
    m = CFG["missing_rate_increase"]
    assert [missing_band(v, m["warning"], m["critical"]) for v in (0.05, 0.0501, 0.20, 0.2001)] == [
        "none",
        "warning",
        "warning",
        "critical",
    ]
    f = CFG["flagged_share_ratio"]
    assert [ratio_band(v, f["none"], f["warning"]) for v in (1.0, 1.6, 0.45, 2.1)] == [
        "none",
        "warning",
        "critical",
        "critical",
    ]
    p = CFG["performance"]
    assert drop_band(0.70, 0.72, 40, p) == "none"
    assert drop_band(0.60, 0.72, 40, p) == "warning"
    assert drop_band(0.50, 0.72, 40, p) == "critical"
    assert drop_band(0.10, 0.72, 29, p) == "insufficient_data"
    assert worst(["none", "insufficient_data", "warning"]) == "warning"


def test_psi_numeric_and_categorical_by_hand():
    # bins follow reference.py: [edge_k-1, edge_k) (searchsorted side='right'), so a value on an edge goes right
    num = {"kind": "numeric", "edges": [5.0], "shares": [0.5, 0.5], "null_share": 0.0}
    labels, expected, actual = shares(num, pd.Series([1.0, 1.0, 1.0, 9.0, np.nan]))
    assert labels == ["(-inf, 5)", "[5, inf)"] and actual.tolist() == [0.75, 0.25]
    assert shares(num, pd.Series([5.0, 1.0]))[2].tolist() == [0.5, 0.5]
    want = (0.75 - 0.5) * math.log(0.75 / 0.5) + (0.25 - 0.5) * math.log(0.25 / 0.5)
    assert psi(expected, actual, 1e-4) == pytest.approx(want, abs=1e-12)
    cat = {"kind": "categorical", "shares": {"COD": 0.5, "UPI": 0.5}, "null_share": 0.0}
    labels, expected, actual = shares(cat, pd.Series(["COD", "BNPL", "UPI", "UPI"]))
    assert labels == ["COD", "UPI", "__other__"] and actual.tolist() == [0.25, 0.5, 0.25]
    want = (0.25 - 0.5) * math.log(0.25 / 0.5) + (0.25 - 1e-4) * math.log(0.25 / 1e-4)
    assert psi(expected, actual, 1e-4) == pytest.approx(want, abs=1e-12)


def test_identical_data_gives_zero_and_rows_per_feature():
    rng = np.random.default_rng(0)
    frame = pd.DataFrame(
        {"tenure_months": rng.integers(0, 30, 500).astype(float), "gender": rng.choice(["Male", "Female"], 500)}
    )
    edges = np.unique(np.quantile(frame["tenure_months"], np.linspace(0, 1, 11)[1:-1])).tolist()
    idx = np.searchsorted(edges, frame["tenure_months"], side="right")
    profile = {
        "columns": {
            "tenure_months": {
                "kind": "numeric",
                "edges": edges,
                "shares": (np.bincount(idx, minlength=len(edges) + 1) / 500).tolist(),
                "null_share": 0.0,
            },
            "gender": {
                "kind": "categorical",
                "shares": frame["gender"].value_counts(normalize=True).to_dict(),
                "null_share": 0.0,
            },
        }
    }
    rows = data_drift(profile, frame, ["tenure_months", "gender"], CFG)
    assert rows["feature"].tolist() == ["tenure_months", "gender"]
    assert rows["psi"].abs().max() < 1e-12 and set(rows["status"]) == {"none"}
    assert list(rows.columns) == ["feature", "kind", "psi", "status", "n_rows", "expected_shares", "actual_shares"]
