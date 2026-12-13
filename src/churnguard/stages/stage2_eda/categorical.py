"""Per-feature categorical test: chi-squared (Yates on 2x2, scipy default), Cramer's V, per-level churn and lift.

Port of V1:src/ml/eda/analyzers/categorical.py:51-152 and 248-end (plots and logging dropped).
"""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np
import pandas as pd
from scipy.stats import chi2_contingency

from churnguard.stages.stage2_eda.narrator import band, categorical_sentence

V_LABELS = ("weak", "moderate", "strong")


def _level(value: object) -> str:
    """A level as text: bools and integral floats become '0', '1', '2'."""
    if isinstance(value, bool | np.bool_):
        return str(int(value))
    if isinstance(value, float | np.floating) and float(value).is_integer():
        return str(int(value))
    return str(value)


def categorical_test(
    x: pd.Series, y: pd.Series, *, alpha: float, v_bands: Sequence[float], hotspot_lift: float, min_expected: float
) -> dict:
    """{'n', 'statistic' (chi2), 'p_value', 'dof', 'cramers_v', 'effect_band', 'low_expected' (bool),
    'levels': [{'level', 'rows', 'churned', 'churn_rate', 'lift', 'hotspot'}] sorted by level as text,
    'narrative'}. Levels are formatted with str(); ints stay '1', '2'."""
    cats = x.astype(object)
    contingency = pd.crosstab(cats, y)
    chi2, p_value, dof, expected = chi2_contingency(contingency)
    n = int(contingency.values.sum())
    min_dim = min(contingency.shape) - 1
    v = float(np.sqrt(chi2 / (n * min_dim))) if min_dim > 0 and n > 0 else 0.0
    overall = float(y[cats.notna()].mean())
    per = y.groupby(cats).agg(["count", "sum", "mean"])
    levels = []
    for value, row in per.iterrows():
        rate = float(row["mean"])
        lift = rate / overall if overall else 0.0
        levels.append(
            {
                "level": _level(value),
                "rows": int(row["count"]),
                "churned": int(row["sum"]),
                "churn_rate": rate,
                "lift": lift,
                "hotspot": bool(lift >= hotspot_lift),
            }
        )
    levels.sort(key=lambda lv: lv["level"])
    effect_band = band(v, v_bands, V_LABELS)
    return {
        "n": n,
        "statistic": float(chi2),
        "p_value": float(p_value),
        "dof": int(dof),
        "cramers_v": v,
        "effect_band": effect_band,
        "low_expected": bool((expected < min_expected).any()),
        "levels": levels,
        "narrative": categorical_sentence(
            str(x.name) if x.name is not None else "feature", v, float(p_value), effect_band
        ),
    }
