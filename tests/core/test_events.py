import numpy as np
import pytest

from churnguard.core.events import EventWriter, MemoryEventSink, PgEventSink, cap_payload


def test_seq_counts_up_and_steps_are_validated():
    sink = MemoryEventSink()
    w = EventWriter(sink, "b1")
    w.stage_start("stage0-ingest", "stage0-ingest started")
    w.step("stage0-ingest", "sha256", "ok", "sha256 db70f1e3 = pinned", {"sha256": "db70"}, 12)
    with pytest.raises(ValueError, match="not a step"):
        w.step("stage0-ingest", "families", "ok", "x")
    with pytest.raises(ValueError):
        w.step("stage0-ingest", "sha256", "fatal", "x")
    assert [(e.seq, e.kind, e.step) for e in sink.events] == [(1, "stage_start", None), (2, "step", "sha256")]
    assert sink.events[1].duration_ms == 12 and sink.events[1].batch_run_id == "b1"


def test_stage_end_payload_drops_decisions_and_checks():
    w = EventWriter(MemoryEventSink(), "b1")
    manifest = {"stage": "stage1-data_cleaning", "decisions": [1], "checks": [2], "metrics": {"rows_in": 5630}}
    e = w.stage_end("stage1-data_cleaning", "warn", "done", manifest, 914)
    assert e.payload == {"stage": "stage1-data_cleaning", "metrics": {"rows_in": 5630}}
    assert (e.kind, e.step, e.level) == ("stage_end", None, "warn")


def test_payload_is_capped_at_32_kb():
    capped = cap_payload({"x": "a" * 40_000, "y": 1})
    assert capped["truncated"] is True and capped["keys"] == ["x", "y"] and capped["original_bytes"] > 32 * 1024
    assert cap_payload({"n": np.int64(3)}) == {"n": 3}


def test_registry_and_reap_events():
    w = EventWriter(MemoryEventSink(), "b1")
    r = w.registry(
        "stage5-evaluation_registry",
        7,
        "v2.0.0 candidate -> staging",
        {"from_stage": "candidate", "to_stage": "staging"},
    )
    assert (r.kind, r.step, r.model_version_id, r.stage) == ("step", "registry", 7, "stage5-evaluation_registry")
    reap = w.reap("3f9a2c1d-5d1b-4f0e-9a43-0c2b8e61d7aa")
    assert (reap.stage, reap.step, reap.level) == (None, "reap", "critical")


@pytest.mark.db
def test_the_pg_sink_writes_rows(settings, test_db):
    from churnguard.core.db import PgRunStore, connect

    with connect(settings, "app", test_db, autocommit=True) as conn:
        store = PgRunStore(conn)
        run_id, _ = store.open_run("training", "manual", None, None)
        w = EventWriter(PgEventSink(conn), run_id)
        w.stage_start("stage0-ingest", "start")
        w.step("stage0-ingest", "check_file", "ok", "found", {"bytes": np.int64(555610)})
        store.close_completed(run_id)
        rows = conn.execute(
            "SELECT seq, stage, kind, step, level::text, payload FROM pipeline_events WHERE batch_run_id = %s "
            "ORDER BY seq",
            (run_id,),
        ).fetchall()
    assert rows == [
        (1, "stage0-ingest", "stage_start", None, "info", {}),
        (2, "stage0-ingest", "step", "check_file", "ok", {"bytes": 555610}),
    ]
