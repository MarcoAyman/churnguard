"""Training policy: threshold selection on VAL, the metric set, the threshold curve, risk tiers and versioning.

ThresholdChoice, ThresholdSelector and MetricSet are ports of AGENTIC/training/policy.py:41-101.
"""

from __future__ import annotations

import re
from collections.abc import Mapping, Sequence
from dataclasses import dataclass

import numpy as np
import pandas as pd
from sklearn.metrics import (
    average_precision_score,
    brier_score_loss,
    confusion_matrix,
    f1_score,
    precision_recall_curve,
    precision_score,
    recall_score,
    roc_auc_score,
)

METRIC_KEYS = [
    "set",
    "n_samples",
    "n_churned",
    "auc_roc",
    "pr_auc",
    "brier_score",
    "threshold",
    "recall",
    "precision",
    "f1",
    "true_positives",
    "false_positives",
    "true_negatives",
    "false_negatives",
    "cost_eur",
    "business_cost_score",
    "flagged",
]
_VERSION = re.compile(r"^v(\d+)\.(\d+)\.(\d+)$")


@dataclass(frozen=True)
class ThresholdChoice:
    threshold: float
    recall: float
    met_target: bool
    method: str  # recall_target_and_precision_floor | precision_floor_only | default_0.5


class ThresholdSelector:
    """Lowest-risk operating point on the VAL precision-recall curve.

    The highest recall among thresholds with precision >= floor AND recall >= target; else the highest recall with
    precision >= floor; else 0.5. Strictly greater recall wins, so the first (lowest) threshold reaching a recall
    level is kept (v1's tie behaviour).
    """

    def __init__(self, recall_target: float, precision_floor: float) -> None:
        self.recall_target = recall_target
        self.precision_floor = precision_floor

    def select(self, y: np.ndarray, proba: np.ndarray) -> ThresholdChoice:
        precisions, recalls, thresholds = precision_recall_curve(y, proba)
        best_t, best_r = None, 0.0
        for p, r, t in zip(precisions[:-1], recalls[:-1], thresholds, strict=True):
            if p >= self.precision_floor and r >= self.recall_target and r > best_r:
                best_t, best_r = t, r
        if best_t is not None:
            return ThresholdChoice(float(best_t), float(best_r), True, "recall_target_and_precision_floor")
        mask = precisions[:-1] >= self.precision_floor
        if mask.any():
            idx = int(np.argmax(recalls[:-1][mask]))
            return ThresholdChoice(
                float(thresholds[mask][idx]), float(recalls[:-1][mask][idx]), False, "precision_floor_only"
            )
        return ThresholdChoice(0.5, 0.0, False, "default_0.5")


class MetricSet:
    """All metrics for one split at one threshold (v1's metrics.json keys plus cost_eur and flagged)."""

    @staticmethod
    def compute(
        name: str, y: np.ndarray, proba: np.ndarray, threshold: float, cost: Mapping, legacy_cost: Mapping
    ) -> dict:
        y = np.asarray(y)
        proba = np.asarray(proba)
        pred = (proba >= threshold).astype(int)
        tn, fp, fn, tp = (int(v) for v in confusion_matrix(y, pred, labels=[0, 1]).ravel())
        return {
            "set": name,
            "n_samples": int(len(y)),
            "n_churned": int(np.sum(y)),
            "auc_roc": float(roc_auc_score(y, proba)),
            "pr_auc": float(average_precision_score(y, proba)),
            "brier_score": float(brier_score_loss(y, proba)),
            "threshold": float(threshold),
            "recall": float(recall_score(y, pred, zero_division=0)),
            "precision": float(precision_score(y, pred, zero_division=0)),
            "f1": float(f1_score(y, pred, zero_division=0)),
            "true_positives": tp,
            "false_positives": fp,
            "true_negatives": tn,
            "false_negatives": fn,
            "cost_eur": int(round(fn * cost["false_negative"] + fp * cost["false_positive"])),
            "business_cost_score": int(round(fn * legacy_cost["false_negative"] + fp * legacy_cost["false_positive"])),
            "flagged": tp + fp,
        }


def threshold_curve(y: np.ndarray, proba: np.ndarray, cost: Mapping, legacy_cost: Mapping) -> pd.DataFrame:
    """precision_recall_curve; one row per threshold, ascending; flagged = count(proba >= threshold); then the cost
    at that threshold under each weight pair, named from the weights (cost_150_15 and cost_5_1 for the config's
    150/15 EUR and the legacy 5/1), computed as MetricSet does (FN x fn weight + FP x fp weight)."""
    y = np.asarray(y)
    proba = np.asarray(proba)
    precisions, recalls, thresholds = precision_recall_curve(y, proba)
    proba_sorted = np.sort(proba)
    flagged = len(proba_sorted) - np.searchsorted(proba_sorted, thresholds, side="left")
    positives = np.sort(proba[y == 1])
    tp = len(positives) - np.searchsorted(positives, thresholds, side="left")
    fn, fp = len(positives) - tp, flagged - tp
    frame = pd.DataFrame(
        {"threshold": thresholds, "precision": precisions[:-1], "recall": recalls[:-1], "flagged": flagged}
    )
    for weights in (cost, legacy_cost):
        name = f"cost_{weights['false_negative']:g}_{weights['false_positive']:g}"
        frame[name] = np.round(fn * weights["false_negative"] + fp * weights["false_positive"]).astype(int)
    return frame


def medium_floor(threshold: float, offset: float, minimum: float) -> float:
    return max(threshold - offset, minimum)


def next_version(base: str, registered: Sequence[str], *, tune: bool) -> str:
    """Frozen run: base. Tune: same major as base, minor = 1 + the highest registered minor of that major
    (base's minor when nothing is registered), patch 0."""
    m = _VERSION.match(base)
    if m is None:
        raise ValueError(f"version {base!r} is not vMAJOR.MINOR.PATCH")
    if not tune:
        return base
    major = int(m.group(1))
    minors = [int(v.group(2)) for v in map(_VERSION.match, registered) if v and int(v.group(1)) == major]
    if not minors:
        return base
    return f"v{major}.{max(minors) + 1}.0"
