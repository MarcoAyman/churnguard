"""Draws one StageView as a terminal pane, and the drawer for the selected stage (STAGE_PIPELINE_PLAN.md 7.3):
INPUT, WHAT IT DID AND MEASURED, OUTPUT, then a chart or a preview. Charts and previews are drawn only for
finished stages and only from stage files whose sha256 matches the manifest; band text comes from the manifest."""

from __future__ import annotations

import altair as alt
import pandas as pd
import streamlit as st

from churnguard.core.stage_view import NOT_IN_RUN, StageView, fmt_value, pane_text
from dashboard import layout, queries
from dashboard.components import tables

STATE_COLOR = {
    "OK": "green",
    "WARN": "orange",
    "CRITICAL": "red",
    "FAILED": "red",
    "BLOCKED": "gray",
    "RUNNING": "blue",
    "WAITING": "gray",
    NOT_IN_RUN: "gray",
}
UNFINISHED = ("WAITING", "RUNNING", "BLOCKED", NOT_IN_RUN)


def _shown(value: object) -> str:
    return layout.MISSING if value is None else fmt_value(value)


def badge(state: str) -> str:
    return f":{STATE_COLOR.get(state, 'gray')}[{state}]"


PANE_KEY = "pane_"  # container key prefix: Streamlit gives a keyed container the class st-key-<key>


def pane_style() -> None:
    """Pane code in PANE_FONT_PX type with PANE_PAD_PX left padding and no right padding (Streamlit pads the code
    element on the right), so a PANE_CHARS line fits the pane at 1280 px (layout.py). Only the panes: the drawer's
    code blocks keep the default."""
    scope = f"[class*='st-key-{PANE_KEY}'] [data-testid='stCode']"
    st.html(
        f"<style>{scope} pre {{ padding-left: {layout.PANE_PAD_PX}px; }} "
        f"{scope} code {{ font-size: {layout.PANE_FONT_PX}px; padding-right: unset; }}</style>"
    )


def render_pane(view: StageView) -> bool:
    """One bordered terminal pane named like the stage's output folder. Returns True when Open was clicked. Every
    line is fitted to PANE_CHARS, so no value is clipped at the pane's right edge."""
    with st.container(border=True, height=layout.PANE_HEIGHT, key=f"{PANE_KEY}{view.name}"):
        st.markdown(f"**{view.name}** {badge(view.state)}")
        st.code(pane_text(view, layout.PANE_CHARS), language=None, wrap_lines=False)
        return st.button("Open", key=f"open_{view.run_id}_{view.name}")


def _lines(column, title: str, lines: list[str]) -> None:
    column.markdown(f"**{title}**")
    if lines:
        column.code("\n".join(lines), language=None, wrap_lines=True)
    else:
        column.caption("none recorded")


def _preview(run_dir, view: StageView, manifest: dict) -> None:
    primary = next((o for o in manifest.get("outputs", []) if o.get("primary")), None)
    if primary is None:
        return
    path = queries.verified_file(run_dir, view.name, primary["path"])
    if path is None:
        st.error(f"{view.name}/{primary['path']} does not match its manifest sha256; not shown.")
        return
    st.markdown(f"**{view.name}/{primary['path']}**")
    if path.suffix == ".csv":
        tables.show(pd.read_csv(path).head(layout.ROW_LIMIT))
    elif path.suffix == ".parquet":
        tables.show(pd.read_parquet(path).head(layout.ROW_LIMIT))
    elif path.suffix == ".json":
        st.json(queries.read_json(path))
    elif path.suffix == ".md":
        st.markdown(path.read_text(encoding=layout.ENCODING))
    else:
        st.caption(f"{path.suffix} file, verified against its manifest sha256; no preview.")


def _drift_chart(run_dir, view: StageView, manifest: dict) -> None:
    path = queries.verified_file(run_dir, view.name, "data_drift.csv")
    if path is None:
        return
    drift = pd.read_csv(path).sort_values("psi", ascending=False)
    chart = (
        alt.Chart(drift)
        .mark_bar()
        .encode(x=alt.X("psi:Q"), y=alt.Y("feature:N", sort="-x"), color="status:N")
        .properties(height=layout.CHART_HEIGHT)
    )
    st.altair_chart(chart, width="stretch")
    bands = next((d for d in manifest.get("decisions", []) if d.get("subject") == "bands"), None)
    if bands:
        st.caption(f"Bands from the manifest: {bands['evidence']}")


def render_drawer(view: StageView, run_dir) -> None:
    st.subheader(f"{view.name} details")
    if view.state in UNFINISHED:
        if view.state == NOT_IN_RUN:
            st.caption(f"{view.name} is not in this run: the run ended without starting it.")
        else:
            st.caption(f"{view.name} is {view.state.lower()}; details appear when it finishes.")
        return
    manifest = queries.manifests(run_dir).get(view.name, {})
    for warning in view.warnings:
        st.warning(warning)
    if view.error:
        st.error(view.error)
    left, middle, right = st.columns(layout.DRAWER_COLUMNS)
    _lines(left, "INPUT", view.inputs)
    middle.markdown("**WHAT IT DID AND MEASURED**")
    tables.show(pd.DataFrame(view.steps), middle, hide_index=True)
    if view.measures:
        measures = pd.DataFrame(
            {"measure": [k for k, _ in view.measures], "value": [_shown(v) for _, v in view.measures]}
        )
        tables.show(measures, middle, styled=False, hide_index=True)
    if manifest.get("decisions"):
        tables.show(pd.DataFrame(manifest["decisions"]), middle, hide_index=True)
    if manifest.get("checks"):
        checks = pd.DataFrame(manifest["checks"]).map(_shown)
        tables.show(checks, middle, styled=False, hide_index=True)
    _lines(right, "OUTPUT", view.outputs + [f"next: {h}" for h in view.handoff])
    if view.name == "stage7-monitoring":
        _drift_chart(run_dir, view, manifest)
    _preview(run_dir, view, manifest)
