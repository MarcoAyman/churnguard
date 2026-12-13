import pytest

from churnguard.core.db import PgRunStore, RunLocked, connect

pytestmark = pytest.mark.db


@pytest.fixture
def store(settings, test_db):
    conn = connect(settings, "app", test_db, autocommit=True)
    yield PgRunStore(conn)
    conn.execute("SELECT pg_advisory_unlock_all()")
    conn.close()


def test_the_run_lock_is_exclusive(settings, test_db, store):
    other = PgRunStore(connect(settings, "app", test_db, autocommit=True))
    store.acquire_lock()
    with pytest.raises(RunLocked):
        other.acquire_lock()
    store.release_lock()
    other.acquire_lock()
    other.release_lock()
    other.conn.close()


def test_open_set_dir_and_fail_a_run(store):
    run_id, started = store.open_run("training", "manual", "c" * 64, "abc1234")
    assert len(run_id) == 36 and started.tzinfo is not None
    store.set_run_dir(run_id, f"runs/20261220-101500_training_{run_id[:8]}/")
    store.close_failed(run_id, "stage1-data_cleaning", "families", "boom")
    row = store.conn.execute(
        "SELECT status::text, failed_stage, failed_step, error_message, run_dir FROM batch_runs "
        "WHERE batch_run_id = %s",
        (run_id,),
    ).fetchone()
    assert row[:4] == ("failed", "stage1-data_cleaning", "families", "boom")
    assert row[4] == f"runs/20261220-101500_training_{run_id[:8]}/"


def test_close_completed(store):
    run_id, _ = store.open_run("training", "manual", "c" * 64, None)
    store.close_completed(run_id)
    row = store.conn.execute(
        "SELECT status::text, completed_at IS NOT NULL FROM batch_runs WHERE batch_run_id = %s", (run_id,)
    ).fetchone()
    assert row == ("completed", True)


def test_reap_marks_stale_running_rows_failed(store):
    stale, _ = store.open_run("training", "manual", "c" * 64, None)
    assert stale in store.reap_stale()
    row = store.conn.execute(
        "SELECT status::text, failed_step FROM batch_runs WHERE batch_run_id = %s", (stale,)
    ).fetchone()
    assert row == ("failed", "reap")
