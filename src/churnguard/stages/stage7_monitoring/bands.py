"""Status bands. Every number comes from pipeline.yaml: stage7-monitoring (RESTRUCTURE_PLAN.md 6.2 to 6.5).
Edges follow the design text: 'none < 0.10, warning 0.10 to 0.20, critical > 0.20'."""

from __future__ import annotations

from collections.abc import Iterable, Mapping, Sequence

STATUS_ORDER = ("none", "insufficient_data", "warning", "critical")


def worst(statuses: Iterable[str]) -> str:
    return max(statuses, key=STATUS_ORDER.index, default="none")


def psi_band(value: float, n_rows: int, cfg: Mapping) -> str:
    if n_rows < cfg["min_rows_psi"]:
        return "insufficient_data"
    if value > cfg["psi"]["critical"]:
        return "critical"
    return "warning" if value >= cfg["psi"]["warning"] else "none"


def rate_band(value: float, warning: float, critical: float) -> str:
    if value > critical:
        return "critical"
    return "warning" if value >= warning else "none"


def unseen_band(share: float, critical: float) -> str:
    if share <= 0:
        return "none"
    return "warning" if share <= critical else "critical"


def missing_band(increase: float, warning: float, critical: float) -> str:
    if increase > critical:
        return "critical"
    return "warning" if increase > warning else "none"


def ratio_band(ratio: float, none_range: Sequence[float], warning_range: Sequence[float]) -> str:
    if none_range[0] <= ratio <= none_range[1]:
        return "none"
    return "warning" if warning_range[0] <= ratio <= warning_range[1] else "critical"


def drop_band(value: float | None, reference: float, n_churned: int, perf: Mapping) -> str:
    if n_churned < perf["min_churners"] or value is None:
        return "insufficient_data"
    drop = reference - value
    if drop > perf["critical_drop"]:
        return "critical"
    return "warning" if drop > perf["warning_drop"] else "none"
