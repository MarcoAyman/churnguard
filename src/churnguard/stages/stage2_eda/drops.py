"""Drop candidates: the written stage 2 step 7 rule (plan section 0.5, conflict 2: numeric and categorical)."""

from __future__ import annotations

import pandas as pd

COLUMNS = ["feature", "kind", "p_value", "effect_size", "rule"]


def drop_candidates(
    numeric: pd.DataFrame, categorical: pd.DataFrame, *, alpha: float, d_small: float, v_weak: float
) -> pd.DataFrame:
    """Numeric: p >= alpha and |d| < d_small (rule 'p >= 0.05 and |d| < 0.2').
    Categorical: p >= alpha and V < v_weak (rule 'p >= 0.05 and V < 0.1'). Numeric first, input order kept."""
    rows = []
    for r in numeric.itertuples(index=False):
        if r.p_value >= alpha and abs(r.cohens_d) < d_small:
            rows.append(
                (r.feature, "numeric", float(r.p_value), float(r.cohens_d), f"p >= {alpha} and |d| < {d_small}")
            )
    for r in categorical.itertuples(index=False):
        if r.p_value >= alpha and r.cramers_v < v_weak:
            rows.append(
                (r.feature, "categorical", float(r.p_value), float(r.cramers_v), f"p >= {alpha} and V < {v_weak}")
            )
    return pd.DataFrame(rows, columns=COLUMNS)
