"""Stage 2's numeric test applied to the 17 engineered features on train (stage 2 is an earlier stage)."""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np
import pandas as pd

from churnguard.stages.stage2_eda.numeric import numeric_test
from churnguard.stages.stage3_feature_engineering.engineer import ENGINEERED_FEATURES

KEYS = ("n", "mean_churn", "mean_stay", "mann_whitney_u", "d_band", "signal")
COLUMNS = ["feature", "cohens_d", "p_value", "variance", "constant", *KEYS]


def engineered_feature_tests(
    engineered: pd.DataFrame, y: pd.Series, *, alpha: float, d_bands: Sequence[float]
) -> pd.DataFrame:
    """For each ENGINEERED_FEATURES column (design 5.3 order first): feature, cohens_d, p_value, variance (train,
    ddof 1), constant (one distinct value on train), then n, mean_churn, mean_stay, mann_whitney_u, d_band, signal."""
    labels = pd.Series(np.asarray(y), index=engineered.index)
    rows = []
    for f in ENGINEERED_FEATURES:
        col = engineered[f]
        r = numeric_test(
            col.rename(f),
            labels,
            alpha=alpha,
            d_bands=d_bands,
            skew_heavy=1.5,
            skew_moderate=0.8,
            outlier_pct=5.0,
        )
        row = {"feature": f, "cohens_d": r["cohens_d"], "p_value": r["p_value"], "variance": float(col.var())}
        row["constant"] = bool(col.nunique(dropna=True) <= 1)
        rows.append({**row, **{k: r[k] for k in KEYS}})
    return pd.DataFrame(rows, columns=COLUMNS)
