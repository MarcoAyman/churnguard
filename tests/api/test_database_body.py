import pytest

from churnguard.api.bodies import database
from churnguard.core.db import PROJECT_TABLES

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


def test_lineage(console_reader):
    pid = console_reader.scalar("SELECT prediction_id FROM predictions ORDER BY prediction_id LIMIT 1")
    assert database.lineage_body(console_reader, pid)["prediction_id"] == pid
    assert database.lineage_body(console_reader, -1) is None
