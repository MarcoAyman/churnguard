from churnguard.core.stage_view import build_view, handoff_problems, pane_text, path_problems, run_views
from churnguard.core.stages import get_stage

S6, S7 = get_stage(6), get_stage(7)


def _manifest(stage, *, status="completed", level="ok", inputs=(), outputs=(), nxt=(), error=None, steps=()):
    return {
        "stage": stage,
        "status": status,
        "level": level,
        "duration_ms": 1500,
        "inputs": list(inputs),
        "outputs": list(outputs),
        "next": list(nxt),
        "warnings": ["unseen categories"] if level == "warn" else [],
        "error": error,
        "metrics": {"scored": 262, "flagged_share": 0.137},
        "steps": list(steps),
    }


M6 = _manifest(
    "stage6-batch_scoring",
    inputs=[{"kind": "file", "path": "landing/incoming/customers_2027-01-19.csv", "sha256": "a" * 64}],
    outputs=[
        {"kind": "file", "path": "contract_report.json", "sha256": "b" * 64, "role": "report"},
        {"kind": "file", "path": "predictions.csv", "sha256": "c" * 64, "role": "export", "primary": True},
        {"kind": "db", "table": "predictions", "role": "truth", "rows_written": 262},
    ],
    nxt=[
        {
            "stage": "stage7-monitoring",
            "reads": ["predictions (this run)", "stage6-batch_scoring/contract_report.json"],
        }
    ],
    steps=[{"name": "land", "status": "ok", "detail": "318 rows", "duration_ms": 5}],
)
M7 = _manifest(
    "stage7-monitoring",
    inputs=[
        {"kind": "file", "path": "stage6-batch_scoring/contract_report.json", "sha256": "b" * 64},
        {"kind": "db", "table": "predictions", "rows": 262},
    ],
)


def test_finished_pane_has_input_steps_measures_output_and_handoff():
    view = build_view(S6, "scoring", M6, [], run_id="r1")
    text = pane_text(view)
    assert view.state == "OK" and text.splitlines()[0] == "stage6-batch_scoring · OK · 1.5 s"  # no dash ruler
    for block in ("INPUT", "STEPS", "MEASURES", "OUTPUT"):
        assert f"\n{block}\n" in text
    assert "landing/incoming/customers_2027-01-19.csv" in text and "predictions +262" in text
    assert "next: stage7-monitoring reads predictions (this run), stage6-batch_scoring/contract_report.json" in text
    assert "scored" in text and "262" in text


def test_running_pane_comes_from_events():
    events = [
        {
            "seq": 1,
            "stage": "stage7-monitoring",
            "kind": "stage_start",
            "step": None,
            "level": "info",
            "message": "started",
            "duration_ms": None,
        },
        {
            "seq": 2,
            "stage": "stage7-monitoring",
            "kind": "step",
            "step": "drift_data",
            "level": "ok",
            "message": "18 inputs: 0 critical",
            "duration_ms": 40,
        },
    ]
    view = build_view(S7, "scoring", None, events, run_id="r1")
    assert view.state == "RUNNING"
    assert [s["name"] for s in view.steps] == ["drift_data", "drift_schema", "drift_prediction", "alert"]
    assert view.steps[0]["status"] == "ok" and view.steps[1]["status"] == "pending"


def test_a_failed_stage_blocks_the_rest():
    failed = _manifest(
        "stage6-batch_scoring",
        status="failed",
        level="error",
        error={"type": "ContractRejected", "message": "missing column OrderCount", "failed_step": "validate"},
    )
    views = run_views("scoring", {"stage6-batch_scoring": failed}, [], run_id="r1")
    assert [v.state for v in views] == ["FAILED", "BLOCKED", "BLOCKED"]
    assert "BLOCKED (stage6-batch_scoring failed)" in pane_text(views[1]) and "OUTPUT" not in pane_text(views[1])
    assert "missing column OrderCount" in pane_text(views[0])


def test_handoff_and_paths():
    assert handoff_problems({"stage6-batch_scoring": M6, "stage7-monitoring": M7}) == []
    broken = {**M7, "inputs": [{**M7["inputs"][0], "sha256": "d" * 64}, M7["inputs"][1]]}
    assert handoff_problems({"stage6-batch_scoring": M6, "stage7-monitoring": broken}) == [
        "stage7-monitoring: stage6-batch_scoring/contract_report.json sha256 dddd differs from its producer (bbbb)"
    ]
    assert path_problems({"stage6-batch_scoring": M6, "stage7-monitoring": M7}, "r1") == []
    odd = {**M7, "inputs": [{"kind": "file", "path": "/home/someone/file.csv", "sha256": "e" * 64}]}
    assert path_problems({"stage7-monitoring": odd}, "r1") == ["stage7-monitoring input /home/someone/file.csv"]


def test_a_finished_run_shows_stages_it_never_ran_as_not_in_this_run():
    """A completed run started with --to N never starts the later stages: they are not waiting for anything."""
    views = run_views("scoring", {"stage6-batch_scoring": M6}, [], run_id="r1", finished=True)
    assert [v.state for v in views] == ["OK", "NOT IN RUN", "NOT IN RUN"]
    text = pane_text(views[1])
    assert "not in this run" in text and "WILL WRITE" not in text and "pending" not in text
    still_running = run_views("scoring", {"stage6-batch_scoring": M6}, [], run_id="r1")
    assert [v.state for v in still_running] == ["OK", "WAITING", "WAITING"]


def test_a_started_stage_without_manifest_after_the_run_ended_is_failed():
    started = [{"stage": "stage7-monitoring", "kind": "stage_start", "step": None, "level": "info", "message": ""}]
    views = run_views("scoring", {"stage6-batch_scoring": M6}, started, run_id="r1", finished=True)
    assert [v.state for v in views] == ["OK", "FAILED", "BLOCKED"]
    assert views[1].error and "no manifest written" in views[1].error
    assert "no manifest written" in pane_text(views[1])
    assert {s["status"] for s in views[1].steps} == {"not run"}
    live = run_views("scoring", {"stage6-batch_scoring": M6}, started, run_id="r1")
    assert [v.state for v in live] == ["OK", "RUNNING", "WAITING"]
