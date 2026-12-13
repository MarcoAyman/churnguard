"""Raw imputer: train medians for six columns, 0 for coupon_used (logic of AUDIT/v1pipe.py:14-24).

Runs first in the feature bundle, so scoring never sees a null in a column the engineer reads.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass

import pandas as pd


@dataclass
class RawImputer:
    medians: dict[str, float]  # train medians, exact floats
    zero_columns: tuple[str, ...]  # filled with 0.0

    @classmethod
    def fit(cls, train: pd.DataFrame, median_columns: Sequence[str], zero_columns: Sequence[str]) -> RawImputer:
        return cls({c: float(train[c].median()) for c in median_columns}, tuple(zero_columns))

    def transform(self, df: pd.DataFrame) -> pd.DataFrame:
        """A copy with nulls filled per column; other columns untouched."""
        out = df.copy()
        for col, median in self.medians.items():
            out[col] = out[col].fillna(median)
        for col in self.zero_columns:
            out[col] = out[col].fillna(0.0)
        return out

    def to_dict(self) -> dict:
        return {"medians": dict(self.medians), "zero_columns": list(self.zero_columns)}

    @classmethod
    def from_dict(cls, data: dict) -> RawImputer:
        return cls({k: float(v) for k, v in data["medians"].items()}, tuple(data["zero_columns"]))
