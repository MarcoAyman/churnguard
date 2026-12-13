"""Global SHAP importance (port of AGENTIC/explain/reasons.py:162-178): xgboost's own TreeSHAP, no shap package."""

from __future__ import annotations

from collections.abc import Mapping, Sequence

import numpy as np
import xgboost as xgb

METHOD = "xgboost pred_contribs (TreeSHAP)"


def global_importance(
    booster: xgb.Booster, x_train: np.ndarray, feature_names: Sequence[str], *, sample: int = 500, seed: int = 42
) -> dict[str, float]:
    """Mean |SHAP| per feature over min(sample, n) train rows (all rows when n <= sample), sorted descending.

    RandomState(seed).choice draws the same rows as v1's np.random.seed(seed); np.random.choice(...) without
    touching the global random state. The bias column of pred_contribs is dropped."""
    n = len(x_train)
    idx = np.random.RandomState(seed).choice(n, size=min(sample, n), replace=False)
    contrib = booster.predict(xgb.DMatrix(x_train[idx]), pred_contribs=True)[:, :-1]
    mean_abs = np.abs(contrib).mean(axis=0)
    ranked = sorted(zip(feature_names, mean_abs.tolist(), strict=True), key=lambda kv: -kv[1])
    return {f: float(v) for f, v in ranked}


def shap_summary(importance: Mapping[str, float], *, sample: int, seed: int, top: int = 10) -> dict:
    """{'method', 'sample', 'seed', 'importance': {...}, 'top': [{'feature', 'mean_abs_shap'} x top]}."""
    return {
        "method": METHOD,
        "sample": sample,
        "seed": seed,
        "importance": dict(importance),
        "top": [{"feature": f, "mean_abs_shap": v} for f, v in list(importance.items())[:top]],
    }
