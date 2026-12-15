import json
import re
from itertools import takewhile

import pytest
from streamlit.testing.v1 import AppTest

from churnguard.core.db import PgRunStore, connect
from churnguard.core.events import EventWriter, PgEventSink
from churnguard.core.paths import REPO_ROOT, make_run_id
from churnguard.core.requests import RequestExists, submit_request
from churnguard.core.stage_view import fmt_value, handoff_problems, path_problems
from churnguard.core.stages import get_stage
from dashboard import layout, queries
from dashboard.logic import poll_interval

pytestmark = [pytest.mark.db, pytest.mark.data]
PAGE = str(REPO_ROOT / "dashboard" / "views" / "pipeline_run.py")  # AppTest resolves relative paths per caller
PANE_HEAD = re.compile(r"stage[0-8]-[a-z_]+\s· ")  # "stage6-batch_scoring · OK · 8.5 s", or wrapped after the name


def _page(params=None):
    at = AppTest.from_file(PAGE, default_timeout=60)
    for k, v in (params or {}).items():
        at.query_params[k] = v
    return at.run()


def _panes(at):
    return [c.value for c in at.code if PANE_HEAD.match(c.value)]


def _head(pane):
    """The header joined: a long stage name keeps its own line and the header goes on in lines that start "· "."""
    lines = pane.splitlines()
    return " ".join([lines[0], *takewhile(lambda line: line.startswith("· "), lines[1:])])


def _flat(pane):
    """The pane text with its line wrapping undone."""
    return " ".join(pane.split())


@pytest.fixture
def running_run(page_env, settings, test_db):
    """A real open run (runner store and event writer), closed at teardown when a test left it running."""
    conn = connect(settings, "app", test_db, autocommit=True)
    store = PgRunStore(conn)
    batch_run_id, started = store.open_run("training", "manual", "f" * 64, None)
    run_id = make_run_id("training", batch_run_id, started)
    (page_env.paths.run_dir(run_id)).mkdir(parents=True)
    store.set_run_dir(batch_run_id, f"runs/{run_id}/")
    events = EventWriter(PgEventSink(conn), batch_run_id)
    events.stage_start("stage0-ingest", "started")
    yield {"run_id": run_id, "batch_run_id": batch_run_id, "store": store, "events": events}
    status = conn.execute("SELECT status::text FROM batch_runs WHERE batch_run_id = %s", (batch_run_id,)).fetchone()[0]
    if status == "running":
        store.close_failed(batch_run_id, "stage0-ingest", None, "test fixture closed")
    conn.close()


def test_check1_running_disables_the_button_and_double_request_is_refused(running_run):
    at = _page()
    assert at.button(key="run_project").disabled
    assert any("Open it" in m.value and running_run["run_id"] in m.value for m in at.markdown)
    request = {"kind": "project", "tune": False, "scenario": "steady", "pace_seconds": 2}
    submit_request(queries.paths().requests_dir, request)
    with pytest.raises(RequestExists):
        submit_request(queries.paths().requests_dir, request)


def test_check1b_a_second_click_shows_a_message_not_a_traceback(page_env):
    submit_request(
        page_env.paths.requests_dir, {"kind": "training", "tune": False, "scenario": "steady", "pace_seconds": 0}
    )
    at = _page()
    at.button(key="run_project").click().run()
    assert not at.exception and any(w.value == "a run is already requested" for w in at.warning)


def test_check2_run_project_writes_exactly_one_request(page_env):
    at = _page()
    at.selectbox(key="kind").set_value("project")
    at.selectbox(key="scenario").set_value("data_drift")
    at.checkbox(key="tune").check()
    at.button(key="run_project").click().run()
    files = list(page_env.paths.requests_dir.glob("*.json"))
    assert [f.name for f in files] == ["pending.json"]
    data = json.loads(files[0].read_text())
    assert data == {"kind": "project", "tune": True, "scenario": "data_drift", "pace_seconds": data["pace_seconds"]}
    assert data["pace_seconds"] == at.select_slider(key="pace").value


def test_check3_failed_project_blocks_stages_6_to_8(page_env):
    at = _page({"training": page_env.failed.training.run_id})
    panes = _panes(at)
    assert len(panes) == 9
    stage5 = next(p for p in panes if _head(p).startswith("stage5-evaluation_registry · "))
    assert "FAILED" in stage5 and "ERROR" in stage5
    for p in panes[6:]:
        assert "BLOCKED (stage5-evaluation_registry failed)" in _flat(p) and "OUTPUT" not in p
    for p in panes[:5]:
        assert any(state in _head(p) for state in ("OK", "WARN")), _head(p)


def test_check4_completed_project_panes_and_paths(page_env):
    done = page_env.done
    at = _page({"training": done.training.run_id})
    panes = _panes(at)
    assert len(panes) == 9
    for p in panes:
        assert "\nINPUT\n" in p and "\nOUTPUT\n" in p, p.splitlines()[0]
    for result in (done.training, done.scoring):
        assert path_problems(queries.manifests(result.run_dir), result.run_id) == []


def test_check5_handoff(page_env, settings, test_db):
    done = page_env.done
    assert handoff_problems(queries.manifests(done.training.run_dir)) == []
    with connect(settings, "read", test_db) as conn:
        row = conn.execute(
            "SELECT model_sha256, bundle_sha256, reference_profile_sha256, artifact_dir FROM "
            "model_versions WHERE stage = 'production'"
        ).fetchone()
    hashes = {"model.ubj": row[0], "feature_bundle.json": row[1], "reference_profile.json": row[2]}
    scoring = queries.manifests(done.scoring.run_dir)
    assert handoff_problems(scoring, hashes) == []
    inputs = {i["path"]: i["sha256"] for i in scoring["stage6-batch_scoring"]["inputs"] if i.get("kind") == "file"}
    for name, sha in hashes.items():
        assert inputs[f"{row[3].rstrip('/')}/{name}"] == sha  # artifact_dir is stored with a trailing slash


def test_check6_query_parameters_choose_run_and_drawer(page_env, running_run):
    done = page_env.done
    at = _page({"training": done.training.run_id, "stage": "stage2-eda"})
    assert any(s.value == "stage2-eda details" for s in at.subheader)
    assert any(done.training.run_id in m.value for m in at.markdown)
    at = _page()
    assert any(running_run["run_id"] in m.value and "RUNNING" in m.value for m in at.markdown)


def test_check7_new_events_show_then_completion_stops_polling(running_run):
    names = get_stage(0).steps[:3]
    for name in names:
        running_run["events"].step("stage0-ingest", name, "ok", f"fixture step {name}")
    at = _page({"run": running_run["run_id"]})
    pane = next(p for p in _panes(at) if _head(p).startswith("stage0-ingest · "))
    assert sum(f"fixture step {n}" in _flat(pane) for n in names) == 3 and "RUNNING" in _head(pane)
    running_run["store"].close_completed(running_run["batch_run_id"])
    assert poll_interval("completed") is None
    at = _page({"run": running_run["run_id"]})
    assert any("COMPLETED" in m.value for m in at.markdown)


def test_a_completed_run_with_to_shows_the_stages_it_never_ran_as_not_in_this_run(page_env, settings):
    import io

    from churnguard.core.runner import RunOptions, run_training

    result = run_training(
        RunOptions(to_stage=0, database="test", mlflow=False),
        settings=settings,
        paths=page_env.paths,
        out=io.StringIO(),
    )
    assert result.status == "completed"
    at = _page({"training": result.run_id})
    assert not at.exception
    heads = dict(_head(p).split(" · ")[:2] for p in _panes(at))
    assert heads.pop("stage0-ingest").startswith("OK")
    assert heads == {get_stage(n).name: "not in this run" for n in range(1, 6)}


def test_a_started_stage_without_manifest_is_failed_once_its_run_ended(running_run):
    running_run["store"].close_failed(running_run["batch_run_id"], None, None, "process killed")
    at = _page({"run": running_run["run_id"]})
    assert not at.exception
    pane = next(p for p in _panes(at) if _head(p).startswith("stage0-ingest · "))
    assert _head(pane).split(" · ")[1] == "FAILED" and "no manifest written" in _flat(pane)
    later = next(p for p in _panes(at) if _head(p).startswith(f"{get_stage(1).name} · "))
    assert "BLOCKED (stage0-ingest failed)" in _flat(later)


def test_pane_headers_are_compact_and_long_lines_scroll(page_env):
    at = _page({"training": page_env.done.training.run_id})
    heads = [_head(p) for p in _panes(at)]
    assert heads and all("---" not in h for h in heads)
    assert re.fullmatch(r"stage0-ingest · OK · \d+\.\d s", heads[0]) or heads[0].startswith("stage0-ingest · WARN")
    assert all(not c.proto.wrap_lines for c in at.code if PANE_HEAD.match(c.value))


def test_every_pane_line_fits_the_pane_and_measures_show_whole_numbers(page_env):
    """At 1280 px a pane shows PANE_CHARS characters (layout.py): a longer line would be clipped at the pane's right
    edge, so a measure like bytes 555,610 would read 555 unless the reader scrolled sideways."""
    done = page_env.done
    panes = _panes(_page({"training": done.training.run_id}))
    assert len(panes) == 9
    assert [line for p in panes for line in p.splitlines() if len(line) > layout.PANE_CHARS] == []
    metrics = queries.manifests(done.training.run_dir)["stage0-ingest"]["metrics"]
    assert fmt_value(metrics["bytes"]) == f"{metrics['bytes']:,}"  # thousands separators
    pane = next(p for p in panes if _head(p).startswith("stage0-ingest · "))
    words = [line.split() for line in pane.splitlines()]
    for key in ("rows", "columns", "bytes", "churned"):
        assert [key, fmt_value(metrics[key])] in words, key


def test_the_page_opens_on_the_latest_run_project(page_env, settings):
    """A later plain training run (--to 0) is the latest run, but the page opens on the latest Run project."""
    import io

    from churnguard.core.runner import RunOptions, run_training

    plain = run_training(
        RunOptions(to_stage=0, database="test", mlflow=False),
        settings=settings,
        paths=page_env.paths,
        out=io.StringIO(),
    )
    at = _page()
    assert not at.exception
    assert len(_panes(at)) == 9 and not any(plain.run_id in m.value for m in at.markdown)
