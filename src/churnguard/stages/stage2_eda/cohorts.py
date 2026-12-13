"""Churn rate per cohort level, with lift and hotspot flags.

Port of V1:src/ml/eda/global_analysis/cohorts.py:86-185, plus the new tenure_zero cohort (tenure_months == 0).
"""

from __future__ import annotations

from collections.abc import Mapping

import numpy as np
import pandas as pd

COLUMNS = ["cohort", "bucket", "count", "churned", "churn_rate", "lift", "hotspot"]


def _level(value: object) -> str:
    if isinstance(value, float | np.floating) and float(value).is_integer():
        return str(int(value))
    return str(value)


def _rows(name: str, groups, overall: float, hotspot_lift: float) -> list[tuple]:
    stats = groups.agg(["count", "sum", "mean"])
    out = []
    for level, row in stats.iterrows():
        count = int(row["count"])
        if count == 0:
            continue
        rate = float(row["mean"])
        lift = rate / overall if overall > 0 else 0.0
        out.append((name, _level(level), count, int(row["sum"]), rate, lift, bool(lift >= hotspot_lift)))
    return out


def cohort_table(df: pd.DataFrame, spec: Mapping, *, hotspot_lift: float) -> pd.DataFrame:
    """Rows per cohort level, in spec order then level order; a 'tenure_zero' cohort (bucket '0') follows the tenure
    cohort when spec has 'tenure'. lift = churn_rate / overall churn rate of df; hotspot = lift >= hotspot_lift.
    Rows with a null cohort column are left out of that cohort."""
    overall = float(df["churn"].mean())
    rows: list[tuple] = []
    for name, s in spec.items():
        col = df[s["column"]]
        if "bins" in s:
            buckets = pd.cut(col, bins=s["bins"], labels=s["labels"], right=True, include_lowest=True)
            rows += _rows(name, df["churn"].groupby(buckets, observed=False), overall, hotspot_lift)
        else:
            rows += _rows(name, df["churn"].groupby(col.astype(object)), overall, hotspot_lift)
        if name == "tenure":
            zero = df.loc[col == 0, "churn"]
            rows += _rows("tenure_zero", zero.groupby(pd.Series("0", index=zero.index)), overall, hotspot_lift)
    return pd.DataFrame(rows, columns=COLUMNS)
