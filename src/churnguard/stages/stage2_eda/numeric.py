"""Per-feature numeric test: Mann-Whitney U, pooled Cohen's d, skew, IQR outliers, signal and transform.

Port of V1:src/ml/eda/analyzers/numeric.py:43-189 and 274-320 (plots and logging dropped).
"""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np
import pandas as pd
from scipy.stats import mannwhitneyu

from churnguard.stages.stage2_eda.narrator import band, numeric_sentence

D_LABELS = ("negligible", "small", "medium", "large")


def _cohens_d(retained: pd.Series, churned: pd.Series) -> float:
    """Pooled-std Cohen's d, churned minus retained (positive: churners have higher values)."""
    n1, n2 = len(retained), len(churned)
    if n1 < 2 or n2 < 2:
        return 0.0
    s1, s2 = retained.std(ddof=1), churned.std(ddof=1)
    pooled = np.sqrt(((n1 - 1) * s1**2 + (n2 - 1) * s2**2) / (n1 + n2 - 2))
    return float((churned.mean() - retained.mean()) / pooled) if pooled > 0 else 0.0


def numeric_test(
    x: pd.Series,
    y: pd.Series,
    *,
    alpha: float,
    d_bands: Sequence[float],
    skew_heavy: float,
    skew_moderate: float,
    outlier_pct: float,
) -> dict:
    """Design 5.2 numeric_tests.csv keys, in order: 'n', 'n_missing', 'mean_churn', 'mean_stay', 'median', 'std',
    'skewness', 'kurtosis' (excess), 'mann_whitney_u', 'p_value', 'cohens_d', 'd_band', 'iqr_low' and 'iqr_high'
    (the 1.5 x IQR outlier fences), 'outlier_pct', 'transform_suggestion', 'narrative', then 'signal'. Signal: strong
    |d| >= 0.8 and p < 0.01, moderate |d| >= 0.5 and p < 0.01, weak |d| >= 0.2 and p < 0.05, else negligible
    (numeric.py:285-292). Transform: 'log1p' |skew| >= skew_heavy; 'log1p (optional)' |skew| >= skew_moderate and
    outlier % >= outlier_pct; else 'none'."""
    series = x.dropna().astype(float)
    retained = x[y == 0].dropna().astype(float)
    churned = x[y == 1].dropna().astype(float)
    try:
        u_stat, p_value = mannwhitneyu(retained, churned, alternative="two-sided")
    except ValueError:
        u_stat, p_value = 0.0, 1.0
    d = _cohens_d(retained, churned)
    skew = float(series.skew())
    q1, q3 = float(series.quantile(0.25)), float(series.quantile(0.75))
    iqr = q3 - q1
    iqr_low, iqr_high = q1 - 1.5 * iqr, q3 + 1.5 * iqr
    outliers = int(((series < iqr_low) | (series > iqr_high)).sum())
    pct = float(outliers / len(series) * 100) if len(series) else 0.0
    d_weak, d_moderate, d_strong = d_bands
    abs_d = abs(d)
    if abs_d >= d_strong and p_value < 0.01:
        signal = "strong"
    elif abs_d >= d_moderate and p_value < 0.01:
        signal = "moderate"
    elif abs_d >= d_weak and p_value < alpha:
        signal = "weak"
    else:
        signal = "negligible"
    if abs(skew) >= skew_heavy:
        transform = "log1p"
    elif abs(skew) >= skew_moderate and pct >= outlier_pct:
        transform = "log1p (optional)"
    else:
        transform = "none"
    effect_band = band(d, d_bands, D_LABELS)
    return {
        "n": int(len(series)),
        "n_missing": int(x.isna().sum()),
        "mean_churn": float(churned.mean()) if len(churned) else 0.0,
        "mean_stay": float(retained.mean()) if len(retained) else 0.0,
        "median": float(series.median()),
        "std": float(series.std()),
        "skewness": skew,
        "kurtosis": float(series.kurt()),
        "mann_whitney_u": float(u_stat),
        "p_value": float(p_value),
        "cohens_d": d,
        "d_band": effect_band,
        "iqr_low": iqr_low,
        "iqr_high": iqr_high,
        "outlier_pct": pct,
        "transform_suggestion": transform,
        "narrative": numeric_sentence(str(x.name) if x.name is not None else "feature", d, float(p_value), effect_band),
        "signal": signal,
    }
