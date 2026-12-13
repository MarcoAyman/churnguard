"""Listwise Pearson correlation and VIF on the numeric columns.

Port of V1:src/ml/eda/global_analysis/correlation.py:51-157. LISTWISE (plan section 0.5, conflict 1): rows with
any null in the numeric columns are dropped first, which is what every pinned number was computed with.
"""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np
import pandas as pd


def correlation_vif(df: pd.DataFrame, columns: Sequence[str], *, moderate: float, strong: float) -> dict:
    """{'sample_size', 'matrix' (DataFrame, listwise Pearson), 'pairs': [{'feature_a', 'feature_b', 'pearson_r',
    'abs_r', 'severity'}] with abs_r >= moderate, sorted by abs_r descending, 'vif': {col: float},
    'max_vif': (col, value)}."""
    sample = df[list(columns)].dropna()
    matrix = sample.corr(method="pearson")
    cols = matrix.columns.tolist()
    pairs = []
    for i, a in enumerate(cols):
        for b in cols[i + 1 :]:
            r = float(matrix.loc[a, b])
            if np.isnan(r) or abs(r) < moderate:
                continue
            pairs.append(
                {
                    "feature_a": a,
                    "feature_b": b,
                    "pearson_r": r,
                    "abs_r": abs(r),
                    "severity": "strong" if abs(r) >= strong else "moderate",
                }
            )
    pairs.sort(key=lambda p: p["abs_r"], reverse=True)
    try:
        diag = np.diag(np.linalg.inv(matrix.values))
        vif = {c: float(v) for c, v in zip(cols, diag, strict=True)}
    except np.linalg.LinAlgError:
        vif = {c: float("inf") for c in cols}
    top = max(vif, key=lambda c: vif[c])
    return {"sample_size": int(len(sample)), "matrix": matrix, "pairs": pairs, "vif": vif, "max_vif": (top, vif[top])}
