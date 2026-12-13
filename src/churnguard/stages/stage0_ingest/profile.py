"""Raw-file profile: shape, nulls, label count, text levels, numeric summaries (no changes to the data)."""

from __future__ import annotations

from collections.abc import Sequence

import pandas as pd


def build_profile(raw: pd.DataFrame, *, label: str, text_columns: Sequence[str]) -> dict:
    nulls = {c: int(n) for c, n in raw.isna().sum().items() if n > 0}
    numeric = raw.select_dtypes("number").columns
    return {
        "rows": int(len(raw)),
        "columns": int(raw.shape[1]),
        "dtypes": {c: str(t) for c, t in raw.dtypes.items()},
        "nulls": nulls,
        "null_cells": int(sum(nulls.values())),
        "null_columns": len(nulls),
        "churned": int(raw[label].sum()),
        "levels": {c: {str(k): int(v) for k, v in raw[c].value_counts().items()} for c in text_columns},
        "numeric": {
            c: {
                "min": float(raw[c].min()),
                "max": float(raw[c].max()),
                "mean": float(raw[c].mean()),
                "median": float(raw[c].median()),
            }
            for c in numeric
            if c != label
        },
    }
