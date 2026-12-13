"""Stage 2's numeric test applied to the 17 engineered features on train (stage 2 is an earlier stage)."""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np
import pandas as pd

from churnguard.stages.stage2_eda.numeric import numeric_test
from churnguard.stages.stage3_feature_engineering.engineer import ENGINEERED_FEATURES

KEYS = ("n", "mean_churn", "mean_stay", "mann_whitney_u", "p_value", "cohens_d", "d_band", "signal")


def engineered_feature_tests(
    engineered: pd.DataFrame, y: pd.Series, *, alpha: float, d_bands: Sequence[float]
) -> pd.DataFrame:
    """For each ENGINEERED_FEATURES column: feature, n, mean_churn, mean_stay, mann_whitney_u, p_value, cohens_d,
    d_band, signal (skewness and transform_suggestion are not used here)."""
    labels = pd.Series(np.asarray(y), index=engineered.index)
    rows = []
    for f in ENGINEERED_FEATURES:
        r = numeric_test(
            engineered[f].rename(f),
            labels,
            alpha=alpha,
            d_bands=d_bands,
            skew_heavy=1.5,
            skew_moderate=0.8,
            outlier_pct=5.0,
        )
        rows.append({"feature": f, **{k: r[k] for k in KEYS}})
    return pd.DataFrame(rows, columns=["feature", *KEYS])
