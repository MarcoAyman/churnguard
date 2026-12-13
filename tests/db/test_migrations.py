import re

import psycopg
import pytest

from churnguard.core.db import MigrationChanged, apply_migrations, connect
from churnguard.core.paths import REPO_ROOT
from churnguard.core.stages import STAGE_NAMES

pytestmark = pytest.mark.db
MIGRATIONS = REPO_ROOT / "db" / "migrations"
EVENT_SQL = (
    "INSERT INTO pipeline_events (batch_run_id, seq, stage, kind, step, level, message) "
    "VALUES (%s, 1, %s, %s, %s, 'info', 'm')"
)


def _closed_run(conn) -> str:
    return conn.execute(
        "INSERT INTO batch_runs (run_type, triggered_by, status, completed_at) "
        "VALUES ('training', 'manual', 'completed', now()) RETURNING batch_run_id"
    ).fetchone()[0]


def test_migrations_are_idempotent(settings, test_db):
    assert apply_migrations(settings, test_db, MIGRATIONS) == []


def test_the_ten_tables_exist(settings, test_db):
    with connect(settings, "admin", test_db) as conn:
        names = {r[0] for r in conn.execute("SELECT tablename FROM pg_tables WHERE schemaname = 'public'")}
    assert names == {
        "training_rows",
        "feature_stats",
        "batch_runs",
        "model_versions",
        "pipeline_events",
        "customers",
        "quarantine_rows",
        "predictions",
        "customer_outcomes",
        "monitor_results",
        "schema_migrations",
    }


def test_run_type_has_training(settings, test_db):
    with connect(settings, "admin", test_db) as conn:
        labels = [r[0] for r in conn.execute("SELECT unnest(enum_range(NULL::run_type))::text")]
    assert labels == ["training", "scoring", "labels"]


def test_stage_checks_list_exactly_the_nine_stages():
    text = (MIGRATIONS / "0001_types_and_training_tables.sql").read_text()
    bodies = [m.group(1) for m in re.finditer(r"IN \(([^)]*'stage0-ingest'[^)]*)\)", text)]
    assert len(bodies) == 2  # batch_runs.failed_stage and pipeline_events.stage
    for body in bodies:
        assert tuple(re.findall(r"'([^']+)'", body)) == STAGE_NAMES


@pytest.mark.parametrize(
    "stage,kind,step,ok",
    [
        ("stage1-data_cleaning", "step", "families", True),
        ("stage1-data_cleaning", "stage_start", None, True),
        (None, "step", "reap", True),
        ("stage9-nothing", "step", "x", False),
        ("stage1-data_cleaning", "log", None, False),
        ("stage1-data_cleaning", "step", None, False),
        ("stage1-data_cleaning", "stage_end", "families", False),
        (None, "step", "families", False),
    ],
)
def test_pipeline_events_checks(settings, test_db, stage, kind, step, ok):
    with connect(settings, "app", test_db) as conn:
        run_id = _closed_run(conn)
        if ok:
            conn.execute(EVENT_SQL, (run_id, stage, kind, step))
        else:
            with pytest.raises(psycopg.errors.CheckViolation):
                conn.execute(EVENT_SQL, (run_id, stage, kind, step))
        conn.rollback()


def test_training_rows_are_insert_only(settings, test_db):
    with connect(settings, "admin", test_db) as conn:
        conn.execute(
            "INSERT INTO training_rows (dataset_sha256, source_row_id, split, churned, gender, city_tier, "
            "marital_status, preferred_payment_mode, preferred_login_device, preferred_order_cat, number_of_address, "
            "number_of_device_registered, cashback_amount, satisfaction_score, complain) VALUES (repeat('a', 64), 1, "
            "'train', false, 'Male', 1, 'Single', 'COD', 'Computer', 'Mobile', 1, 1, 10.5, 3, false)"
        )
        with pytest.raises(psycopg.errors.RaiseException, match="insert-only"):
            conn.execute("UPDATE training_rows SET split = 'val' WHERE source_row_id = 1")
        conn.rollback()


def test_one_running_run_at_a_time(settings, test_db):
    with connect(settings, "app", test_db) as conn:
        conn.execute("INSERT INTO batch_runs (run_type, triggered_by) VALUES ('training', 'manual')")
        with pytest.raises(psycopg.errors.UniqueViolation):
            conn.execute("INSERT INTO batch_runs (run_type, triggered_by) VALUES ('training', 'manual')")
        conn.rollback()


def test_training_runs_may_reuse_the_same_source_file(settings, test_db):
    with connect(settings, "app", test_db) as conn:
        for _ in range(2):
            conn.execute(
                "INSERT INTO batch_runs (run_type, triggered_by, status, completed_at, source_sha256) "
                "VALUES ('training', 'manual', 'completed', now(), repeat('b', 64))"
            )
        conn.rollback()


def test_a_failed_run_needs_a_stage_and_a_message(settings, test_db):
    with connect(settings, "app", test_db) as conn:
        with pytest.raises(psycopg.errors.CheckViolation):
            conn.execute(
                "INSERT INTO batch_runs (run_type, triggered_by, status, completed_at) "
                "VALUES ('training', 'manual', 'failed', now())"
            )
        conn.rollback()


def test_the_read_role_cannot_write(settings, test_db):
    with connect(settings, "read", test_db) as conn:
        conn.execute("SELECT count(*) FROM batch_runs")
        with pytest.raises(psycopg.errors.InsufficientPrivilege):
            conn.execute("INSERT INTO batch_runs (run_type, triggered_by) VALUES ('training', 'manual')")
        conn.rollback()


def test_the_mlflow_schema_belongs_to_the_app_role(settings, test_db):
    with connect(settings, "admin", test_db) as conn:
        owner = conn.execute("SELECT nspowner::regrole::text FROM pg_namespace WHERE nspname = 'mlflow'").fetchone()
    assert owner == ("churnguard_app",)


def test_a_changed_migration_is_refused(settings, test_db, tmp_path):
    changed = tmp_path / "0001_types_and_training_tables.sql"
    changed.write_text((MIGRATIONS / changed.name).read_text() + "\n-- edited\n")
    with pytest.raises(MigrationChanged, match="append-only"):
        apply_migrations(settings, test_db, tmp_path)
