"""PSI per raw input against models/registry/<version>/reference_profile.json (built by stage 4 from the train
split: numeric quantile inner edges and bin shares on non-null values, categorical level shares, null_share).
PSI = sum((a - e) * ln(a / e)), shares floored (ported from AGENTIC/drift/psi.py lines 94-97). Unseen levels
go to an '__other__' bucket whose expected share is 0 (floored). Numeric bins are [edge_k-1, edge_k), the same
searchsorted(side='right') rule stage 4 used to build the reference shares."""

from __future__ import annotations

from collections.abc import Mapping, Sequence

import numpy as np
import pandas as pd

from churnguard.stages.stage7_monitoring.bands import psi_band

OTHER = "__other__"
DRIFT_COLUMNS = ["feature", "kind", "psi", "status", "n_rows", "expected_shares", "actual_shares"]


def psi(expected: np.ndarray, actual: np.ndarray, floor: float) -> float:
    e = np.clip(np.asarray(expected, dtype=float), floor, None)
    a = np.clip(np.asarray(actual, dtype=float), floor, None)
    return float(np.sum((a - e) * np.log(a / e)))


def _bin_labels(edges: Sequence[float]) -> list[str]:
    if not edges:
        return ["(-inf, inf)"]
    inner = [f"[{lo:g}, {hi:g})" for lo, hi in zip(edges, edges[1:], strict=False)]
    return [f"(-inf, {edges[0]:g})", *inner, f"[{edges[-1]:g}, inf)"]


def shares(spec: Mapping, values: pd.Series) -> tuple[list[str], np.ndarray, np.ndarray]:
    """(bin labels, expected shares, actual shares) on the non-null values."""
    present = values.dropna()
    n = max(len(present), 1)
    if spec["kind"] == "numeric":
        edges = np.asarray(spec["edges"], dtype=float)
        idx = np.searchsorted(edges, present.astype(float).to_numpy(), side="right")
        actual = np.bincount(idx, minlength=len(edges) + 1) / n
        return _bin_labels(list(spec["edges"])), np.asarray(spec["shares"], dtype=float), actual
    levels = list(spec["shares"])
    as_text = present.astype(str)
    counts = as_text.where(as_text.isin(levels), OTHER).value_counts()
    actual = np.array([counts.get(level, 0) for level in levels] + [counts.get(OTHER, 0)], dtype=float) / n
    expected = np.array([spec["shares"][level] for level in levels] + [0.0])
    return [*levels, OTHER], expected, actual


def data_drift(profile: Mapping, frame: pd.DataFrame, columns: Sequence[str], cfg: Mapping) -> pd.DataFrame:
    """One row per input: feature, kind, psi, status, n_rows, expected_shares, actual_shares (label: share)."""
    rows = []
    for col in columns:
        spec = profile["columns"][col]
        labels, expected, actual = shares(spec, frame[col])
        value = psi(expected, actual, cfg["share_floor"])
        n_rows = int(frame[col].notna().sum())
        rows.append(
            {
                "feature": col,
                "kind": spec["kind"],
                "psi": value,
                "status": psi_band(value, n_rows, cfg),
                "n_rows": n_rows,
                "expected_shares": dict(zip(labels, np.round(expected, 6).tolist(), strict=True)),
                "actual_shares": dict(zip(labels, np.round(actual, 6).tolist(), strict=True)),
            }
        )
    return pd.DataFrame(rows, columns=DRIFT_COLUMNS)
