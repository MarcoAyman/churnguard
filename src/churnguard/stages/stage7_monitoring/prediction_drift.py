"""Prediction drift: PSI of this run's scores against the reference '__score__' column, the flagged share against
the flagged share of that same column, and the mean probability (recorded, no band). Both references come from one
population, the out-of-sample scores of the scoreable train and val customers that stage 4 stored in the
production model's reference_profile.json (hash-checked on load; no copy in pipeline.yaml)."""

from __future__ import annotations

from collections.abc import Mapping

import numpy as np
import pandas as pd

from churnguard.stages.stage7_monitoring.bands import psi_band, ratio_band
from churnguard.stages.stage7_monitoring.drift import psi, shares

SCORE_COLUMN = "__score__"


def reference_flagged_share(profile: Mapping) -> float:
    return float(profile["columns"][SCORE_COLUMN]["flagged_share"])


def prediction_drift(
    profile: Mapping, probabilities: np.ndarray, *, high_count: int, scored: int, cfg: Mapping
) -> dict:
    labels, expected, actual = shares(profile["columns"][SCORE_COLUMN], pd.Series(probabilities, dtype=float))
    value = psi(expected, actual, cfg["share_floor"])
    reference = reference_flagged_share(profile)
    flagged = high_count / scored if scored else 0.0
    ratio = flagged / reference if reference else 0.0
    f = cfg["flagged_share_ratio"]
    return {
        "score_psi": {
            "psi": value,
            "status": psi_band(value, scored, cfg),
            "n_rows": scored,
            "expected_shares": dict(zip(labels, np.round(expected, 6).tolist(), strict=True)),
            "actual_shares": dict(zip(labels, np.round(actual, 6).tolist(), strict=True)),
        },
        "flagged_share": {
            "value": flagged,
            "reference": reference,
            "ratio": ratio,
            "status": ratio_band(ratio, f["none"], f["warning"]) if scored else "insufficient_data",
        },
        "mean_probability": {
            "value": float(np.mean(probabilities)) if scored else None,
            "reference": None,
            "status": "none",
        },
    }
