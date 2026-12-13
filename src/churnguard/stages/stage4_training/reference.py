"""Drift reference profile (port of AGENTIC/drift/psi.py:35-85).

Changed: NaN is dropped before computing edges and shares, each column records its null_share, categorical shares
are a {level: share} mapping, and the model score is profiled as the column '__score__'.
"""

from __future__ import annotations

import json
from collections.abc import Sequence
from pathlib import Path

import numpy as np
import pandas as pd

PROFILE_FORMAT = "churnguard.reference_profile/1"
SCORE_COLUMN = "__score__"


def _numeric(values: pd.Series, bins: int) -> dict:
    """Quantile inner edges and bin shares on the non-null values, plus the null share."""
    raw = values.astype(float)
    kept = raw.dropna().to_numpy()
    null_share = float(raw.isna().mean()) if len(raw) else 0.0
    if len(kept) == 0:
        return {"kind": "numeric", "edges": [], "shares": [0.0], "null_share": null_share}
    inner = np.unique(np.quantile(kept, np.linspace(0, 1, bins + 1)[1:-1]))
    idx = np.searchsorted(inner, kept, side="right")
    counts = np.bincount(idx, minlength=len(inner) + 1)
    return {
        "kind": "numeric",
        "edges": inner.tolist(),
        "shares": (counts / len(kept)).tolist(),
        "null_share": null_share,
    }


class ReferenceProfile:
    """Per-column bin edges or categories with the training shares."""

    def __init__(self, columns: dict, n_rows: int) -> None:
        self.columns = columns
        self.n_rows = n_rows

    @classmethod
    def fit(
        cls,
        df: pd.DataFrame,
        *,
        numeric: Sequence[str],
        categorical: Sequence[str],
        bins: int,
        scores: np.ndarray | None = None,
    ) -> ReferenceProfile:
        """Numeric: quantile inner edges on non-null values, 'shares' list, 'null_share'.
        Categorical: 'shares' {level as str: share} on non-null values, 'null_share'.
        scores: the column '__score__' (numeric, same binning)."""
        cols: dict = {}
        for col in numeric:
            cols[col] = _numeric(df[col], bins)
        for col in categorical:
            series = df[col]
            kept = series.dropna().astype(str)
            shares = kept.value_counts(normalize=True).sort_index()
            cols[col] = {
                "kind": "categorical",
                "shares": {str(k): float(v) for k, v in shares.items()},
                "null_share": float(series.isna().mean()) if len(series) else 0.0,
            }
        if scores is not None:
            cols[SCORE_COLUMN] = _numeric(pd.Series(np.asarray(scores, dtype=float)), bins)
        return cls(cols, len(df))

    def to_dict(self) -> dict:
        return {"format": PROFILE_FORMAT, "n_rows": self.n_rows, "columns": self.columns}

    def save(self, path: Path) -> None:
        Path(path).write_text(json.dumps(self.to_dict(), indent=2) + "\n", encoding="utf-8")

    @classmethod
    def load(cls, path: Path) -> ReferenceProfile:
        data = json.loads(Path(path).read_text(encoding="utf-8"))
        if data.get("format") != PROFILE_FORMAT:
            raise ValueError(f"{path} is not a {PROFILE_FORMAT} file")
        return cls(data["columns"], data["n_rows"])
