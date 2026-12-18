"""Drift reference profile (port of the v1 PSI reference profile).

Stage 4 fits it on the train customers a live file may hold (gate_complete_mask: tenure and order count present).

Changed: NaN is dropped before computing edges and shares, each column records its null_share, categorical shares
are a {level: share} mapping, and the model score is profiled as the column '__score__' with its n, mean probability
and flagged share at the decision threshold. Stage 4 passes the out-of-sample scores of the scoreable train and
val customers (train out of fold, val by the production model); stage 7 reads both score references from here.
Edges are observed values (inverted-CDF quantiles) strictly above the
minimum, and a bin is [edge_k-1, edge_k) (searchsorted side='right'): the first bin holds the minimum and every other
bin holds its own left edge, so no bin is structurally empty (a PSI never divides by a share of 0 by construction).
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
    inner = np.unique(np.quantile(kept, np.linspace(0, 1, bins + 1)[1:-1], method="inverted_cdf"))
    inner = inner[inner > kept.min()]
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
        threshold: float | None = None,
    ) -> ReferenceProfile:
        """Numeric: quantile inner edges on non-null values, 'shares' list, 'null_share'.
        Categorical: 'shares' {level as str: share} on non-null values, 'null_share'.
        scores: the column '__score__' (numeric, same binning) plus 'n', 'mean_probability' and, when threshold is
        given, 'flagged' = the count of scores >= threshold and 'flagged_share' = flagged / n."""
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
            raw = np.asarray(scores)
            values = raw.astype(float)
            block = _numeric(pd.Series(values), bins)
            block["n"] = int(len(values))
            # the mean in the model's own dtype (float32 from predict_proba), the value plan 0.4 pins
            block["mean_probability"] = float(raw.mean()) if len(values) else 0.0
            if threshold is not None:
                block["flagged"] = int((values >= threshold).sum())
                block["flagged_share"] = float((values >= threshold).mean()) if len(values) else 0.0
            cols[SCORE_COLUMN] = block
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
