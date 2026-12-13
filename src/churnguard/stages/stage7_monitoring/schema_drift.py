"""Schema drift (RESTRUCTURE_PLAN.md 6.3): quarantine rate, added and missing columns, unseen category share per
text column (counted by stage 6 on every received row, before quarantine), missing rate per nullable input
against the training null share. Rows are monitor_results-shaped dicts."""

from __future__ import annotations

from collections.abc import Mapping, Sequence

import pandas as pd

from churnguard.core.contract.customers import TEXT_ALLOWED
from churnguard.stages.stage7_monitoring.bands import missing_band, rate_band, unseen_band


def _row(subject: str, metric: str, value: float, reference: float | None, n_rows: int, status: str, **details) -> dict:
    return {
        "monitor": "schema_drift",
        "subject": subject,
        "metric": metric,
        "value": float(value),
        "reference_value": reference,
        "n_rows": n_rows,
        "status": status,
        "details": details,
    }


def schema_drift(
    report: Mapping, profile: Mapping, frame: pd.DataFrame, nullable: Sequence[str], cfg: Mapping
) -> list[dict]:
    received = int(report["rows_received"])
    q = cfg["quarantine_rate"]
    rate = report["rows_quarantined"] / received if received else 0.0
    extra = list(report["extra_columns"])
    rows = [
        _row("file", "quarantine_rate", round(rate, 6), None, received, rate_band(rate, q["warning"], q["critical"])),
        _row("file", "column_added", len(extra), 0, received, "warning" if extra else "none", columns=extra),
        _row("file", "column_missing", 0, 0, received, "none"),
    ]
    for col in TEXT_ALLOWED:
        counts = report["unseen_levels"].get(col, {})
        share = sum(counts.values()) / received if received else 0.0
        status = unseen_band(share, cfg["unseen_share"]["critical"])
        rows.append(_row(col, "unseen_share", round(share, 6), 0.0, received, status, levels=counts))
    m = cfg["missing_rate_increase"]
    for col in nullable:
        value = float(frame[col].isna().mean()) if len(frame) else 0.0
        reference = float(profile["columns"][col]["null_share"])
        status = missing_band(value - reference, m["warning"], m["critical"])
        rows.append(_row(col, "missing_rate", round(value, 6), reference, len(frame), status))
    return rows
