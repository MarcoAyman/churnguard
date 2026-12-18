from dataclasses import replace
from io import StringIO

import pytest

from churnguard.core.events import MemoryEventSink
from churnguard.core.manifest import read_manifest
from churnguard.core.paths import Paths
from churnguard.core.runner import RunOptions, StageFailed, load_stage_module, run_training
from churnguard.core.stages import get_stage
from fakes import MemoryRunStore, fake_loader

ABC = "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad"


def _run(tmp_path, behaviours=None, **opts):
    store, sink, out = MemoryRunStore(), MemoryEventSink(), StringIO()
    result = run_training(
        RunOptions(**opts),
        paths=Paths(work=tmp_path),
        out=out,
        run_store=store,
        event_sink=sink,
        stage_loader=fake_loader(behaviours or {}),
    )
    return result, store, sink, out.getvalue()


def test_a_clean_run_writes_one_folder_and_manifest_per_stage(tmp_path):
    result, store, _, _ = _run(tmp_path, to_stage=1)
    assert (result.exit_code, result.status) == (0, "completed")
    assert sorted(p.name for p in result.run_dir.iterdir()) == ["stage0-ingest", "stage1-data_cleaning"]
    m = read_manifest(result.run_dir / "stage1-data_cleaning" / "manifest.json")
    assert (m["status"], m["level"]) == ("completed", "ok")
    assert [s["name"] for s in m["steps"]] == list(get_stage(1).steps)
    assert m["config"]["section"] == "stage1-data_cleaning" and len(m["code"]["code_sha256"]) == 64
    assert store.runs[result.batch_run_id]["status"] == "completed"
    assert store.runs[result.batch_run_id]["run_dir"] == f"runs/{result.run_id}/"
    assert not store.locked


def test_events_are_sequenced_per_run(tmp_path):
    result, _, sink, _ = _run(tmp_path, to_stage=0)
    assert [(e.seq, e.kind, e.step) for e in sink.events] == [
        (1, "stage_start", None),
        (2, "step", "check_file"),
        (3, "step", "sha256"),
        (4, "step", "read_sheet"),
        (5, "step", "profile"),
        (6, "step", "write"),
        (7, "stage_end", None),
    ]
    assert all(e.batch_run_id == result.batch_run_id for e in sink.events)


def test_terminal_output_has_the_header_blocks_and_footer(tmp_path):
    result, _, _, text = _run(tmp_path, to_stage=1)
    lines = text.splitlines()
    assert lines[0].startswith(f"ChurnGuard train   training {result.run_id}   config ")
    assert lines[1] == f"run folder runs/{result.run_id}/"
    assert lines[2] == "--- stage0-ingest ----------------------------------------------------- training 1 of 2"
    assert "  .. check_file               check_file done" in lines
    assert lines[-1] == f"run {result.run_id} finished OK, exit 0"


def test_a_failing_step_fails_the_stage_and_blocks_the_rest(tmp_path):
    def stage1(ctx):
        with ctx.step("schema") as s:
            s.detail = "20 columns present"
        with ctx.step("families"):
            raise StageFailed("family rule found 1,470 families, expected 1,471")

    result, store, sink, text = _run(tmp_path, {1: stage1})
    assert (result.exit_code, result.failed_stage) == (1, "stage1-data_cleaning")
    m = read_manifest(result.run_dir / "stage1-data_cleaning" / "manifest.json")
    assert (m["status"], m["level"]) == ("failed", "error")
    assert (m["error"]["failed_step"], m["error"]["type"]) == ("families", "StageFailed")
    assert m["steps"][-1]["status"] == "failed"
    row = store.runs[result.batch_run_id]
    assert (row["status"], row["failed_stage"], row["failed_step"]) == ("failed", "stage1-data_cleaning", "families")
    lines = text.splitlines()
    assert lines[-5] == (
        "--- stage2-eda -------------------------------------------------------- BLOCKED (stage1-data_cleaning failed)"
    )
    assert lines[-2].startswith("--- stage5-evaluation_registry ") and lines[-2].endswith(" BLOCKED")
    assert lines[-1] == f"run {result.run_id} FAILED at stage1-data_cleaning, exit 1. Fix it, then: make train"
    assert (sink.events[-1].kind, sink.events[-1].level) == ("stage_end", "error")
    assert not (result.run_dir / "stage2-eda").exists()


def test_an_unexpected_exception_is_recorded_with_its_step(tmp_path):
    def stage0(ctx):
        with ctx.step("check_file"):
            raise ZeroDivisionError("boom")

    result, *_ = _run(tmp_path, {0: stage0}, to_stage=0)
    m = read_manifest(result.run_dir / "stage0-ingest" / "manifest.json")
    assert result.exit_code == 1
    assert (m["error"]["type"], m["error"]["failed_step"]) == ("ZeroDivisionError", "check_file")


def test_an_unknown_step_name_fails_the_stage(tmp_path):
    def stage0(ctx):
        with ctx.step("families"):
            pass

    result, *_ = _run(tmp_path, {0: stage0}, to_stage=0)
    assert result.exit_code == 1


def test_warnings_raise_the_level_and_an_alert_sets_exit_2(tmp_path):
    def stage0(ctx):
        with ctx.step("check_file") as s:
            s.warn("odd but fine")
        ctx.warn("something to look at")
        ctx.alert = True

    result, *_ = _run(tmp_path, {0: stage0}, to_stage=0)
    assert result.exit_code == 2 and result.levels == {"stage0-ingest": "warn"}


def test_input_file_checks_the_producing_manifest(tmp_path):
    def stage0(ctx):
        ctx.out("raw.parquet").write_bytes(b"abc")
        ctx.add_output_file("raw.parquet", role="artifact", rows=1, columns=1, primary=True)

    def stage1(ctx):
        path = ctx.input_file("stage0-ingest", "raw.parquet")
        assert path.read_bytes() == b"abc"
        path.write_bytes(b"tampered")
        ctx.input_file("stage0-ingest", "raw.parquet")

    result, *_ = _run(tmp_path, {0: stage0, 1: stage1}, to_stage=1)
    m = read_manifest(result.run_dir / "stage1-data_cleaning" / "manifest.json")
    assert m["inputs"][0] == {
        "kind": "file",
        "path": "stage0-ingest/raw.parquet",
        "from_stage": "stage0-ingest",
        "sha256": ABC,
        "rows": 1,
        "columns": 1,
    }
    assert "differs from its manifest" in m["error"]["message"]


def test_a_missing_stage_module_fails_cleanly():
    # every real stage is built now, so point a real spec at a package that does not exist
    unbuilt = replace(get_stage(8), number=99, name="stage99-not-built")
    with pytest.raises(StageFailed, match="not built yet"):
        load_stage_module(unbuilt)


def test_reaped_runs_get_a_reap_event(tmp_path):
    store, sink = MemoryRunStore(), MemoryEventSink()
    store.stale = ["3f9a2c1d-5d1b-4f0e-9a43-0c2b8e61d7aa"]
    run_training(
        RunOptions(to_stage=0),
        paths=Paths(work=tmp_path),
        out=StringIO(),
        run_store=store,
        event_sink=sink,
        stage_loader=fake_loader({}),
    )
    assert (sink.events[0].seq, sink.events[0].stage, sink.events[0].step) == (1, None, "reap")


def test_an_interrupt_closes_the_run_as_failed_and_reraises(tmp_path):
    def interrupted(ctx):
        raise KeyboardInterrupt

    store, sink = MemoryRunStore(), MemoryEventSink()
    with pytest.raises(KeyboardInterrupt):
        run_training(
            RunOptions(to_stage=1),
            paths=Paths(work=tmp_path),
            out=StringIO(),
            run_store=store,
            event_sink=sink,
            stage_loader=fake_loader({1: interrupted}),
        )
    (run,) = store.runs.values()
    assert (run["status"], run["failed_stage"]) == ("failed", "stage1-data_cleaning")
    assert run["error_message"].startswith("KeyboardInterrupt") and not store.locked
