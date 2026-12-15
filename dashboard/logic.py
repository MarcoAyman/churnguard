"""Pure page logic for the Pipeline run page (STAGE_PIPELINE_PLAN.md 7.4 to 7.6) and the display formats every
table and caption uses. No Streamlit import."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from datetime import datetime
from decimal import Decimal

import pandas as pd

from churnguard.core.stage_view import StageView
from dashboard import layout

RUN_KEYS = ("training", "scoring", "labels", "run")


def poll_interval(status: str | None, *, pending: bool = False) -> float | None:
    """The fragment timer (7.6): only while the shown run is running or pending.json waits for the watcher; a
    finished run never polls. For a Run project, the page passes "running" until project.json says it ended."""
    return layout.POLL_SECONDS if status == "running" or pending else None


def request_notice(pending_age: float | None, *, running: bool) -> str | None:
    """What the page says while landing/requests/pending.json waits for the watcher (7.4)."""
    if pending_age is None:
        return None
    if pending_age <= layout.WATCHER_TIMEOUT_SECONDS:
        return "Requested. Waiting for the watcher to start it."
    return "Request queued behind the running run" if running else "Watcher not responding. Start it: make up"


def pick_run(
    query: Mapping[str, str], runs: pd.DataFrame, *, running: str | None, latest_project: str | None = None
) -> str | None:
    """The run to open: a known run from ?training= / ?scoring= / ?labels= / ?run=, else the running run, else
    the latest Run project (its training run: all nine stage panes), else the latest run, else None."""
    known = set(runs["run_id"]) if len(runs) else set()
    for key in RUN_KEYS:
        if query.get(key) in known or (query.get(key) and query.get(key) == running):
            return query[key]
    if running is not None:
        return running
    if latest_project in known:
        return latest_project
    return None if runs.empty else runs.iloc[0]["run_id"]


def follow_stage(query: Mapping[str, str], views: Sequence[StageView]) -> str | None:
    """The drawer's stage: ?stage= when it is one of the panes, else the running stage, else the failed one,
    else the next waiting stage after a finished one, else the last finished stage, else the first pane."""
    names = [v.name for v in views]
    if query.get("stage") in names:
        return query["stage"]
    for state in ("RUNNING", "FAILED"):
        hit = next((v.name for v in views if v.state == state), None)
        if hit:
            return hit
    done = [v.name for v in views if v.state in ("OK", "WARN", "CRITICAL")]
    waiting = [v.name for v in views if v.state == "WAITING"]
    return waiting[0] if waiting and done else (done[-1] if done else (names[0] if names else None))


def _missing(value: object) -> bool:
    return value is None or (not isinstance(value, str | bytes | list | dict | tuple) and bool(pd.isna(value)))


def fmt_ts(value: object) -> str:
    """A timestamp as YYYY-MM-DD HH:MM UTC (naive values are UTC); an em dash when missing."""
    if _missing(value):
        return layout.MISSING
    stamp = pd.Timestamp(value)
    stamp = stamp.tz_localize("UTC") if stamp.tzinfo is None else stamp.tz_convert("UTC")
    return stamp.strftime(layout.TS_FORMAT)


def fmt_p(value: object) -> str:
    """A p-value in scientific notation (9.1e-44), never a run of zeros; an em dash when missing."""
    return layout.MISSING if _missing(value) else f"{float(value):.1e}"


def _holds(series: pd.Series, kind: type) -> bool:
    return series.dtype == object and bool(series.map(lambda v: isinstance(v, kind)).any())


def table(frame: pd.DataFrame):
    """What st.dataframe gets: timestamps to the minute in UTC, p-values in scientific notation, floats to
    TABLE_PRECISION decimals (whole-number columns as integers) and an em dash for every missing value. A Styler;
    a frame above STYLE_MAX_CELLS comes back as a frame with the dash only in its text columns."""
    shown = frame.copy()
    for col in shown.columns:
        series = shown[col]
        if pd.api.types.is_datetime64_any_dtype(series) or _holds(series, datetime):
            shown[col] = series.map(fmt_ts)
        elif _holds(series, Decimal):
            shown[col] = pd.to_numeric(series, errors="coerce")
    for col in shown.select_dtypes("float").columns:
        values = shown[col].dropna()
        if col not in layout.P_VALUE_COLUMNS and len(values) and (values % 1 == 0).all():
            shown[col] = shown[col].astype("Int64")
    if shown.size > layout.STYLE_MAX_CELLS:
        text = [c for c in shown.columns if shown[c].dtype == object]
        shown[text] = shown[text].where(shown[text].notna(), layout.MISSING)
        return shown
    styler = shown.style.format(na_rep=layout.MISSING, precision=layout.TABLE_PRECISION)
    p_columns = [c for c in shown.columns if c in layout.P_VALUE_COLUMNS]
    return styler.format(fmt_p, subset=p_columns) if p_columns else styler


def drift_table(drift: pd.DataFrame) -> pd.DataFrame:
    """Data-drift PSI per feature (rows) and run (columns, in the order given: run start), with the latest run's
    status as the first column; features by their latest PSI, highest first."""
    frame = drift.astype({"psi": float})
    order = list(dict.fromkeys(frame["run_dir"]))
    psi = frame.pivot_table(index="subject", columns="run_dir", values="psi")[order]
    psi = psi.sort_values(order[-1], ascending=False, na_position="last")
    latest = frame[frame["run_dir"] == order[-1]].set_index("subject")["status"]
    psi.insert(0, "status", latest.reindex(psi.index))
    psi.columns.name = None
    return psi


def shap_top(rows: Sequence[Mapping], n: int) -> pd.DataFrame:
    """The n features with the largest mean |SHAP|, largest first."""
    frame = pd.DataFrame(list(rows))
    return frame.sort_values("mean_abs_shap", ascending=False).head(n).reset_index(drop=True)


def tenure_segments(seg: pd.DataFrame, bucket: int) -> pd.DataFrame:
    """Tenure segments that hold rows, in tenure order, labelled as month ranges (`0–5`, `6–11`) with the churn
    rate and the row count, so a segment with no churners reads 0.0 %, not as a missing bar."""
    out = seg[seg["n"] > 0].sort_values("tenure_from").reset_index(drop=True)
    out["segment"] = [f"{int(start)}–{int(start) + bucket - 1}" for start in out["tenure_from"]]
    out["label"] = [f"{float(rate):.1%} of {int(n):,}" for rate, n in zip(out["churn_rate"], out["n"], strict=True)]
    return out
