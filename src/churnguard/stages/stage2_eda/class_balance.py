"""Class balance of the train split. Port of V1:src/ml/eda/global_analysis/class_balance.py:49-81, 138-175."""

from __future__ import annotations

from collections.abc import Sequence

import pandas as pd

_LEVELS = (
    ("balanced", "none", "close to balanced: default training works"),
    ("moderate", "algorithmic_weights", "mildly imbalanced: class weights alone usually handle it"),
    (
        "heavy",
        "weights_plus_threshold_tuning",
        "heavily imbalanced: combine class weights with an explicit threshold (0.5 would collapse recall)",
    ),
    ("severe", "stack_multiple_strategies", "severely imbalanced: one strategy will not suffice"),
)


def class_balance(y: pd.Series, bands: Sequence[float]) -> dict:
    """{'rows', 'churned', 'retained', 'churn_rate', 'imbalance_ratio' (retained / churned), 'severity',
    'strategy', 'rationale'}; severity from bands [2, 5, 10]: balanced, moderate, heavy, severe."""
    counts = y.value_counts()
    total = int(counts.sum())
    churned = int(counts.get(1, 0))
    retained = int(counts.get(0, 0))
    churn_rate = float(churned / total) if total else 0.0
    ratio = float(retained / churned) if churned > 0 else float("inf")
    idx = next((i for i, edge in enumerate(bands) if ratio < edge), len(bands))
    severity, strategy, why = _LEVELS[idx]
    return {
        "rows": total,
        "churned": churned,
        "retained": retained,
        "churn_rate": churn_rate,
        "imbalance_ratio": ratio,
        "severity": severity,
        "strategy": strategy,
        "rationale": f"ratio {ratio:.2f}:1 is {why}",
    }
