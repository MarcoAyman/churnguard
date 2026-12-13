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
    """Design 5.2 categorical_tests.csv keys, in order: 'n_levels', 'chi2', 'dof', 'p_value', 'min_expected' (the
    smallest expected cell count), 'cramers_v', 'v_band', 'hotspot_levels' (levels with lift >= hotspot_lift, joined
    by ', '), 'narrative', then 'n', 'low_expected' (bool) and 'levels': [{'level', 'count', 'churned',
    'churn_rate', 'lift', 'hotspot'}] sorted by level as text. Levels are formatted with str(); ints stay '1', '2'."""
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
                "count": int(row["count"]),
                "churned": int(row["sum"]),
                "churn_rate": rate,
                "lift": lift,
                "hotspot": bool(lift >= hotspot_lift),
            }
        )
    levels.sort(key=lambda lv: lv["level"])
    effect_band = band(v, v_bands, V_LABELS)
    return {
        "n_levels": int(len(levels)),
        "chi2": float(chi2),
        "dof": int(dof),
        "p_value": float(p_value),
        "min_expected": float(expected.min()),
        "cramers_v": v,
        "v_band": effect_band,
        "hotspot_levels": ", ".join(lv["level"] for lv in levels if lv["hotspot"]),
        "narrative": categorical_sentence(
            str(x.name) if x.name is not None else "feature", v, float(p_value), effect_band
        ),
        "n": n,
        "low_expected": bool((expected < min_expected).any()),
        "levels": levels,
    }
