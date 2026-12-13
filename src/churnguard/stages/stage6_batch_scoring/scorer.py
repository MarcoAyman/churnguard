"""Batch scoring (STAGE_PIPELINE_PLAN.md 5.6 step 6): bundle (raw imputer, engineer, preprocessor), booster,
probability; SHAP per input summed per source column; top 3 positive reasons; the snapshot of the 18 validated
raw inputs plus the list of imputed fields. The frame dtypes equal core.training_rows.coerce_frame's, which is
what makes live probabilities equal the training-time ones (test_scorer.py)."""

from __future__ import annotations

import time
from collections.abc import Iterator
from dataclasses import dataclass

import numpy as np
import pandas as pd
import xgboost as xgb

from churnguard.core.contract.customers import INPUT_COLUMNS, TEXT_ALLOWED
from churnguard.stages.stage3_feature_engineering.bundle import FeatureBundle
from churnguard.stages.stage6_batch_scoring.reasons import top_reasons

INT_INPUTS = ("city_tier", "number_of_address", "number_of_device_registered", "satisfaction_score", "complain")


@dataclass
class ScoredChunk:
    customer_ids: list[str]
    probability: np.ndarray
    reasons: list[list[dict]]
    snapshots: list[dict]
    duration_ms: int


def live_frame(rows: pd.DataFrame) -> pd.DataFrame:
    """customer_id + the 18 inputs with training dtypes: ints int64, text object, other numerics float64
    (Decimal from Postgres to float, NULL to NaN, complain bool to 0/1)."""
    out = pd.DataFrame({"customer_id": rows["customer_id"].astype(str).tolist()})
    for col in INPUT_COLUMNS:
        values = rows[col]
        if col in TEXT_ALLOWED:
            out[col] = values.astype(object).tolist()
        elif col in INT_INPUTS:
            out[col] = pd.Series([int(v) for v in values], dtype=np.int64)
        else:
            out[col] = pd.to_numeric(
                pd.Series([None if v is None else float(v) for v in values], dtype=object), errors="coerce"
            ).astype(np.float64)
    return out


def snapshot(row: pd.Series) -> dict:
    snap: dict = {}
    imputed = []
    for col in INPUT_COLUMNS:
        value = row[col]
        if isinstance(value, str):
            snap[col] = value
        elif pd.isna(value):
            snap[col] = None
            imputed.append(col)
        else:
            v = float(value)
            snap[col] = int(v) if v.is_integer() else v
    snap["imputed"] = imputed
    return snap


def score_frame(bundle: FeatureBundle, booster: xgb.Booster, frame: pd.DataFrame, *, k: int = 3) -> ScoredChunk:
    t0 = time.perf_counter()
    x = bundle.transform(frame)
    dmatrix = xgb.DMatrix(x, feature_names=list(bundle.feature_names))
    probability = booster.predict(dmatrix).astype(np.float64)
    contrib = booster.predict(dmatrix, pred_contribs=True)[:, :-1]
    engineered = bundle.engineered(frame).reset_index(drop=True)
    raw = frame[list(INPUT_COLUMNS)].reset_index(drop=True)
    reasons = top_reasons(contrib, list(bundle.feature_sources), raw, engineered, k=k)
    snapshots = [snapshot(frame.iloc[i]) for i in range(len(frame))]
    return ScoredChunk(
        frame["customer_id"].astype(str).tolist(),
        probability,
        reasons,
        snapshots,
        int((time.perf_counter() - t0) * 1000),
    )


def score_in_chunks(
    bundle: FeatureBundle, booster: xgb.Booster, frame: pd.DataFrame, *, chunk_size: int, k: int = 3
) -> Iterator[ScoredChunk]:
    for start in range(0, len(frame), chunk_size):
        yield score_frame(bundle, booster, frame.iloc[start : start + chunk_size].reset_index(drop=True), k=k)
