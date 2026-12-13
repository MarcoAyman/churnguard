"""Scaler + one-hot preprocessor with an exact, pickle-free serving path (port of AGENTIC/features/preprocessor.py).

fit() uses scikit-learn (median imputer + StandardScaler on numeric columns, most-frequent imputer + OneHotEncoder
on object columns, numeric block first) exactly like v1's PreprocessorBuilder, then copies the fitted numbers out.
transform() is ONE numpy implementation used both in training and in scoring, so no second code path can drift.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import OneHotEncoder, StandardScaler


class Preprocessor:
    def __init__(self) -> None:
        self.numeric_cols: list[str] = []
        self.categorical_cols: list[str] = []
        self.numeric_medians: list[float] = []
        self.means: list[float] = []
        self.scales: list[float] = []
        self.categories: list[list[str]] = []
        self.categorical_fill: list[str] = []

    @property
    def feature_names(self) -> list[str]:
        names = list(self.numeric_cols)
        for col, cats in zip(self.categorical_cols, self.categories, strict=True):
            names.extend(f"{col}_{c}" for c in cats)
        return names

    def fit(self, x: pd.DataFrame) -> Preprocessor:
        self.numeric_cols = x.select_dtypes(include=[np.number]).columns.tolist()
        self.categorical_cols = x.select_dtypes(include=["object", "category", "string"]).columns.tolist()
        num = x[self.numeric_cols]
        imp = SimpleImputer(strategy="median").fit(num)
        scaler = StandardScaler().fit(imp.transform(num))
        self.numeric_medians = imp.statistics_.astype(float).tolist()
        self.means = scaler.mean_.astype(float).tolist()
        self.scales = scaler.scale_.astype(float).tolist()
        if self.categorical_cols:
            cat = x[self.categorical_cols]
            cimp = SimpleImputer(strategy="most_frequent").fit(cat)
            enc = OneHotEncoder(handle_unknown="ignore", sparse_output=False).fit(cimp.transform(cat))
            self.categorical_fill = [str(v) for v in cimp.statistics_]
            self.categories = [[str(c) for c in cats] for cats in enc.categories_]
        return self

    def transform(self, x: pd.DataFrame) -> np.ndarray:
        missing = [c for c in self.numeric_cols + self.categorical_cols if c not in x.columns]
        if missing:
            raise KeyError(f"missing input columns: {missing}")
        num = x[self.numeric_cols].to_numpy(dtype=np.float64, copy=True)
        nan = np.isnan(num)
        if nan.any():
            num[nan] = np.take(np.asarray(self.numeric_medians), np.nonzero(nan)[1])
        num -= np.asarray(self.means)
        num /= np.asarray(self.scales)
        blocks = [num]
        for i, col in enumerate(self.categorical_cols):
            values = x[col].astype(object).where(x[col].notna(), self.categorical_fill[i]).astype(str).to_numpy()
            cats = np.asarray(self.categories[i], dtype=object)
            blocks.append((values[:, None] == cats[None, :]).astype(np.float64))
        return np.hstack(blocks)

    def to_dict(self) -> dict:
        return {
            k: getattr(self, k)
            for k in (
                "numeric_cols",
                "categorical_cols",
                "numeric_medians",
                "means",
                "scales",
                "categories",
                "categorical_fill",
            )
        }

    @classmethod
    def from_dict(cls, data: dict) -> Preprocessor:
        pre = cls()
        for k, v in data.items():
            setattr(pre, k, v)
        return pre
