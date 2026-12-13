"""FeatureBundle: raw imputer + feature engineering + preprocessor in ONE artifact (the training/serving skew guard).

Port of AGENTIC/features/bundle.py, upgraded to format /2: the raw imputer runs first (a null hour_spend_on_app no
longer crashes the engineer at scoring time) and frames may carry a customer_id column. Written once by stage 3,
read by every scorer, so a scorer cannot pair a preprocessor with the wrong engineer.
"""

from __future__ import annotations

import json
from collections.abc import Mapping
from pathlib import Path

import numpy as np
import pandas as pd

from churnguard.core.contract.customers import INPUT_COLUMNS
from churnguard.stages.stage3_feature_engineering.engineer import (
    SINGLE_SOURCE,
    TARGET,
    FeatureEngineer,
    FeatureSpec,
)
from churnguard.stages.stage3_feature_engineering.imputer import RawImputer
from churnguard.stages.stage3_feature_engineering.preprocessor import Preprocessor

BUNDLE_FORMAT = "churnguard.feature_bundle/2"


def to_model_frame(df: pd.DataFrame) -> pd.DataFrame:
    """customer_id as the index, then INPUT_COLUMNS, then churn when present; the split column is dropped.
    This is the exact frame shape the v1 engineer was fitted on."""
    frame = df.set_index("customer_id") if "customer_id" in df.columns else df
    columns = list(INPUT_COLUMNS) + ([TARGET] if TARGET in frame.columns else [])
    return frame.loc[:, columns]


class FeatureBundle:
    def __init__(
        self, spec: FeatureSpec, imputer: RawImputer, engineer: FeatureEngineer, preprocessor: Preprocessor
    ) -> None:
        self.spec = spec
        self.imputer = imputer
        self.engineer = engineer
        self.preprocessor = preprocessor

    @classmethod
    def fit(cls, section: Mapping, train: pd.DataFrame) -> FeatureBundle:
        """imputer.fit(train) -> engineer.fit(model frame of imputed train) -> preprocessor.fit(engineered train)."""
        spec = FeatureSpec.from_section(section)
        imputer = RawImputer.fit(train, section["impute_median"], section["impute_zero"])
        frame = to_model_frame(imputer.transform(train))
        engineer = FeatureEngineer(spec).fit(frame)
        preprocessor = Preprocessor().fit(engineer.transform(frame))
        return cls(spec, imputer, engineer, preprocessor)

    def engineered(self, df: pd.DataFrame) -> pd.DataFrame:
        """Impute + engineer: 32 columns, index customer_id."""
        return self.engineer.transform(to_model_frame(self.imputer.transform(df)))

    def transform(self, df: pd.DataFrame) -> np.ndarray:
        """Engineered -> preprocessor: float64 array (n, 38)."""
        return self.preprocessor.transform(self.engineered(df))

    @property
    def feature_names(self) -> list[str]:
        return self.preprocessor.feature_names

    @property
    def feature_sources(self) -> list[str]:
        """Reason group per model input: one-hot levels -> their categorical column; a feature computed from ONE raw
        column (target encodings, flags, tiers) -> that column; multi-source features -> themselves."""
        single = {**{dst: src for src, dst in self.spec.target_encoded.items()}, **SINGLE_SOURCE}
        pre = self.preprocessor
        sources = [single.get(c, c) for c in pre.numeric_cols]
        for col, cats in zip(pre.categorical_cols, pre.categories, strict=True):
            sources.extend([col] * len(cats))
        return sources

    @property
    def input_columns(self) -> list[str]:
        """The canonical raw columns a scorer must receive."""
        s = self.spec
        return [*s.one_hot, *s.target_encoded, *s.numeric, *s.passthrough]

    def to_dict(self) -> dict:
        return {
            "format": BUNDLE_FORMAT,
            "spec": self.spec.to_dict(),
            "imputer": self.imputer.to_dict(),
            "engineer": self.engineer.to_dict(),
            "preprocessor": self.preprocessor.to_dict(),
            "feature_names": self.feature_names,
            "feature_sources": self.feature_sources,
            "input_columns": self.input_columns,
        }

    def save(self, path: Path) -> None:
        Path(path).write_text(json.dumps(self.to_dict(), indent=2) + "\n", encoding="utf-8")

    @classmethod
    def load(cls, path: Path) -> FeatureBundle:
        data = json.loads(Path(path).read_text(encoding="utf-8"))
        if data.get("format") != BUNDLE_FORMAT:
            raise ValueError(f"{path} is not a {BUNDLE_FORMAT} file")
        spec = FeatureSpec.from_section(data["spec"])
        return cls(
            spec,
            RawImputer.from_dict(data["imputer"]),
            FeatureEngineer.from_dict(spec, data["engineer"]),
            Preprocessor.from_dict(data["preprocessor"]),
        )
