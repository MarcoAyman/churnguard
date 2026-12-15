"""Pipeline run page (STAGE_PIPELINE_PLAN.md 7): Run project through a request file, one terminal pane per stage
from manifests and pipeline_events, a polling fragment while a run is running, replay of any past run. Every
number on this page comes from batch_runs, pipeline_events or a stage manifest of a real run."""

import streamlit as st

from churnguard.core import requests as reqs
from churnguard.core.config import SettingsError
from churnguard.core.db import DatabaseUnavailable
from churnguard.core.stage_view import project_views, run_views
from dashboard import layout, logic, queries
from dashboard.components.stage_view import badge, pane_style, render_drawer, render_pane

paths = queries.paths()
st.title("Pipeline run")
pane_style()

try:
    db = queries.get_db()
    runs = queries.recent_runs(db, layout.RECENT_RUNS)
except (DatabaseUnavailable, SettingsError) as exc:
    st.error(str(exc))
    st.stop()

running_rows = runs[runs["status"] == "running"]
running = None if running_rows.empty else running_rows.iloc[0]["run_id"]

with st.container(border=True):
    left, middle, right = st.columns(layout.CONTROL_COLUMNS)
    kind = left.selectbox("Run", list(reqs.REQUEST_KINDS), key="kind")
    scenario = middle.selectbox("Scenario for the simulated month", list(reqs.SCENARIOS), key="scenario")
    pace = right.select_slider(
        "Pace (seconds per step)", options=list(layout.PACE_CHOICES), value=layout.DEFAULT_PACE, key="pace"
    )
    tune = st.checkbox("Re-tune with Optuna", key="tune")
    clicked = st.button("Run project", key="run_project", type="primary", disabled=running is not None)
    if running is not None:
        st.markdown(f"Run `{running}` is running. [Open it](?run={running})")
    if clicked:
        try:
            reqs.submit_request(
                paths.requests_dir, {"kind": kind, "tune": tune, "scenario": scenario, "pace_seconds": pace}
            )
        except reqs.RequestExists:
            st.warning("a run is already requested")
    pending_age = reqs.pending_age_seconds(paths.requests_dir)
    notice = logic.request_notice(pending_age, running=running is not None)
    if notice:
        st.info(notice)

if runs.empty:
    st.info("No run yet. Press Run project to start the first one.")
    st.stop()


def _project(run_row) -> dict | None:
    """runs/<training run>/project.json when this training run is a Run project, else None."""
    if run_row["run_type"] != "training":
        return None
    project_file = paths.base / run_row["run_dir"] / "project.json"
    return queries.read_json(project_file) if project_file.exists() else None


def _is_project(run_row) -> bool:
    if run_row["run_type"] != "training":
        return False
    request = paths.base / run_row["run_dir"] / "request.json"
    return _project(run_row) is not None or (request.exists() and queries.read_json(request).get("kind") == "project")


query = dict(st.query_params)
trainings = runs[runs["run_type"] == "training"]
latest_project = next((r["run_id"] for _, r in trainings.iterrows() if _is_project(r)), None)
selected = logic.pick_run(query, runs, running=running, latest_project=latest_project)
run_ids = list(runs["run_id"])
choice = st.selectbox(
    "Run to show", run_ids, index=run_ids.index(selected) if selected in set(run_ids) else 0, key="run_choice"
)
row = runs[runs["run_id"] == choice].iloc[0]


def _ref(run_row) -> dict:
    folder = paths.base / run_row["run_dir"]
    return {
        "run_id": run_row["run_id"],
        "manifests": queries.manifests(folder),
        "events": queries.events(db, run_row["batch_run_id"]),
        "finished": run_row["status"] != "running",
    }


def _views(run_row, frame):
    if not _is_project(run_row):
        ref = _ref(run_row)
        return run_views(
            run_row["run_type"], ref["manifests"], ref["events"], run_id=ref["run_id"], finished=ref["finished"]
        )
    project = _project(run_row)
    scoring = None
    if project and project.get("scoring"):
        hit = frame[frame["run_id"] == project["scoring"]]
        scoring = None if hit.empty else _ref(hit.iloc[0])
    elif project and project.get("status") == "running":
        live = frame[(frame["status"] == "running") & (frame["run_type"] == "scoring")]
        scoring = None if live.empty else _ref(live.iloc[0])
    return project_views(_ref(run_row), scoring, project)


def _activity(run_row, frame) -> dict:
    """What decides polling; when it changes the whole page reruns (7.6). A Run project counts as running until
    its project.json says it ended (the training row completes before the simulated month is scored)."""
    project = _project(run_row)
    return {
        "status": "running" if project and project.get("status") == "running" else run_row["status"],
        "row_status": run_row["status"],
        "pending": reqs.pending_age_seconds(paths.requests_dir) is not None,
        "running": tuple(frame[frame["status"] == "running"]["run_id"]),
    }


activity = _activity(row, runs)
interval = logic.poll_interval(activity["status"], pending=activity["pending"])


@st.fragment(run_every=interval)
def live_panes():
    fresh = queries.recent_runs(db, layout.RECENT_RUNS)
    hit = fresh[fresh["run_id"] == choice]
    current = row if hit.empty else hit.iloc[0]
    if _activity(current, fresh) != activity:
        st.rerun()
    status = current["status"].upper()
    if current["status"] == "failed" and current["failed_stage"]:
        status = f"{status} at {current['failed_stage']}, step {current['failed_step']}"
    st.markdown(f"**{current['run_type']}** run `{current['run_id']}`: {status}")
    project = _project(current)
    if project and project.get("scoring"):
        st.markdown(f"simulated month: scoring run `{project['scoring']}`, project {project['status'].upper()}")
    views = _views(current, fresh)
    for start in range(0, len(views), layout.PANE_COLUMNS):
        columns = st.columns(layout.PANE_COLUMNS)
        for column, view in zip(columns, views[start : start + layout.PANE_COLUMNS], strict=False):
            with column:
                if render_pane(view):
                    st.query_params["stage"] = view.name
    pinned = dict(st.query_params)
    if "stage" in pinned and st.button("Follow live", key="follow_live"):
        del st.query_params["stage"]
        pinned.pop("stage")
    stage = logic.follow_stage(pinned, views)
    picked = next((v for v in views if v.name == stage), None)
    if picked is not None:
        owner = fresh[fresh["run_id"] == picked.run_id]
        folder = paths.base / (current["run_dir"] if owner.empty else owner.iloc[0]["run_dir"])
        st.markdown(f"Drawer: {picked.name} {badge(picked.state)}")
        render_drawer(picked, folder)


live_panes()
