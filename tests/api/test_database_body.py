import inspect

import pytest

from churnguard.api.bodies import database
from churnguard.core.db import PROJECT_TABLES, PgRunStore
from churnguard.core.events import PgEventSink
from churnguard.core.runner import _db_handles, _execute

pytestmark = [pytest.mark.db, pytest.mark.data]


def test_schema_lists_ten_tables_and_six_views_with_keys(console_reader):
    body = database.schema_body(console_reader)
    assert sorted(t["name"] for t in body["tables"]) == sorted(PROJECT_TABLES)
    assert [v["name"] for v in body["views"]] == list(database.VIEWS)
    tables = {t["name"]: t for t in body["tables"]}
    assert tables["batch_runs"]["primary_key"] == ["batch_run_id"]
    fks = {(f["column"], f["table"]) for f in tables["predictions"]["foreign_keys"]}
    assert ("batch_run_id", "batch_runs") in fks and ("model_version_id", "model_versions") in fks
    assert tables["predictions"]["insert_only"] and not tables["customers"]["insert_only"]
    assert "stage6-batch_scoring" in tables["predictions"]["writers"]
    assert tables["predictions"]["has_run_filter"] and not tables["model_versions"]["has_run_filter"]
    views = {v["name"]: v for v in body["views"]}
    assert "v_customer_latest_risk" in views["v_top_at_risk"]["reads"]
    assert {"predictions", "batch_runs", "model_versions"} <= set(views["v_prediction_lineage"]["reads"])
    count = console_reader.scalar("SELECT count(*) FROM predictions")
    assert tables["predictions"]["rows"] == count


def test_enum_columns_name_their_type_and_labels(console_reader):
    """information_schema says USER-DEFINED for an enum; the body names the enum and its labels in order."""
    body = database.schema_body(console_reader)
    tables = {t["name"]: t for t in body["tables"]}
    tier = next(c for c in tables["predictions"]["columns"] if c["name"] == "risk_tier")
    assert tier["type"] == "risk_tier"
    assert tier["enum"] == ["HIGH", "MEDIUM", "LOW", "ONBOARDING"]
    plain = next(c for c in tables["predictions"]["columns"] if c["name"] == "prediction_id")
    assert plain["type"] == "bigint" and plain["enum"] is None
    views = {v["name"]: v for v in body["views"]}
    assert next(c for c in views["v_top_at_risk"]["columns"] if c["name"] == "risk_tier")["enum"] == tier["enum"]
    every = [c["type"] for o in body["tables"] + body["views"] for c in o["columns"]]
    assert "USER-DEFINED" not in every


def test_the_runner_writes_named_beside_the_stage_writers(console_reader):
    """The stage contracts list batch_runs under stages 6-8 and pipeline_events under stage 5 only; the runner opens
    a batch_runs row for every run and logs every stage to pipeline_events. Checked against the code."""
    assert "INSERT INTO batch_runs" in inspect.getsource(PgRunStore.open_run)
    assert "INSERT INTO pipeline_events" in inspect.getsource(PgEventSink.write)
    assert "run_store.open_run(" in inspect.getsource(_execute)  # every run of any kind
    assert "PgEventSink(conn)" in inspect.getsource(_db_handles)
    assert database.RUNNER_WRITES == {"batch_runs": "opens_every_run", "pipeline_events": "logs_every_stage"}
    tables = {t["name"]: t for t in database.schema_body(console_reader)["tables"]}
    assert tables["batch_runs"]["runner_writes"] == "opens_every_run"
    assert tables["pipeline_events"]["runner_writes"] == "logs_every_stage"
    assert tables["predictions"]["runner_writes"] is None


def test_rows_respect_the_allow_list_limit_and_run_filter(console_reader):
    run = console_reader.scalar("SELECT batch_run_id::text FROM predictions ORDER BY prediction_id LIMIT 1")
    body = database.rows_body(console_reader, "predictions", 5, run)
    assert body["columns"][0] == "prediction_id" and len(body["rows"]) <= 5
    assert body["total"] == console_reader.scalar("SELECT count(*) FROM predictions WHERE batch_run_id = %s", (run,))
    with pytest.raises(database.UnknownObject):
        database.rows_body(console_reader, "pg_authid", 5, None)
    with pytest.raises(database.BadRows):
        database.rows_body(console_reader, "predictions", 0, None)
    with pytest.raises(database.BadRows):
        database.rows_body(console_reader, "predictions", 5, "not-a-uuid")
    with pytest.raises(database.BadRows):
        database.rows_body(console_reader, "model_versions", 5, run)


def test_rows_accept_any_uuid_spelling_and_page_in_primary_key_order(console_reader):
    run = console_reader.scalar("SELECT batch_run_id::text FROM predictions ORDER BY prediction_id LIMIT 1")
    body = database.rows_body(console_reader, "predictions", 5, f"urn:uuid:{run.upper()}")
    assert body["run"] == run and body["rows"]
    ids = [r[0] for r in database.rows_body(console_reader, "predictions", 50, None)["rows"]]
    assert ids == sorted(ids)


def test_lineage(console_reader):
    pid = console_reader.scalar("SELECT prediction_id FROM predictions ORDER BY prediction_id LIMIT 1")
    assert database.lineage_body(console_reader, pid)["prediction_id"] == pid
    assert database.lineage_body(console_reader, -1) is None
