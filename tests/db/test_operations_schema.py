from datetime import date

import psycopg
import pytest

from churnguard.core.db import connect
from ops_helpers import insert_customer, insert_model_version, insert_run

pytestmark = pytest.mark.db


def _prediction(conn, run_id, customer_id, mv_id, p, threshold=0.3, floor=0.15):
    return conn.execute(
        "INSERT INTO predictions (batch_run_id, customer_id, model_version_id, as_of_date, churn_probability, "
        "threshold_used, medium_floor_used, shap_top_reasons, features_snapshot) VALUES (%s, %s, %s, %s, %s, %s, "
        "%s, '[]', '{}') RETURNING prediction_id, risk_tier::text, churn_label",
        (run_id, customer_id, mv_id, date(2027, 1, 19), p, threshold, floor),
    ).fetchone()


@pytest.mark.parametrize("p,tier", [(0.3, "HIGH"), (0.299, "MEDIUM"), (0.15, "MEDIUM"), (0.1499, "LOW")])
def test_tier_of_is_the_only_tier_rule(settings, test_db, p, tier):
    with connect(settings, "admin", test_db) as conn:
        assert conn.execute("SELECT tier_of(%s, 0.3, 0.15)::text", (p,)).fetchone()[0] == tier


def test_prediction_tier_and_label_are_generated(settings, test_db):
    with connect(settings, "admin", test_db) as conn:
        mv = insert_model_version(conn)
        run = insert_run(conn)
        insert_customer(conn, "C-1", run)
        insert_customer(conn, "C-2", run)
        assert _prediction(conn, run, "C-1", mv, 0.3)[1:] == ("HIGH", True)
        assert _prediction(conn, run, "C-2", mv, 0.2)[1:] == ("MEDIUM", False)
        conn.rollback()


def test_a_prediction_must_use_its_models_thresholds(settings, test_db):
    with connect(settings, "admin", test_db) as conn:
        mv = insert_model_version(conn)
        run = insert_run(conn)
        insert_customer(conn, "C-1", run)
        with pytest.raises(psycopg.errors.ForeignKeyViolation):
            _prediction(conn, run, "C-1", mv, 0.5, threshold=0.31)
        conn.rollback()


@pytest.mark.parametrize("table_sql", ["UPDATE predictions SET churn_probability = 0.9", "DELETE FROM predictions"])
def test_predictions_are_insert_only(settings, test_db, table_sql):
    with connect(settings, "admin", test_db) as conn:
        mv = insert_model_version(conn)
        run = insert_run(conn)
        insert_customer(conn, "C-1", run)
        _prediction(conn, run, "C-1", mv, 0.4)
        with pytest.raises(psycopg.errors.RaiseException, match="insert-only"):
            conn.execute(table_sql)
        conn.rollback()


def test_overlapping_outcome_windows_are_refused_and_skippable(settings, test_db):
    sql = (
        "INSERT INTO customer_outcomes (customer_id, window_start, window_end, churned, source, observed_at, "
        "labels_batch_run_id) VALUES ('C-1', %s, %s, false, 'simulated', now(), %s)"
    )
    with connect(settings, "admin", test_db) as conn:
        run = insert_run(conn, "labels")
        insert_customer(conn, "C-1", run)
        conn.execute(sql, (date(2027, 1, 19), date(2027, 2, 18), run))
        cur = conn.execute(sql + " ON CONFLICT DO NOTHING", (date(2027, 2, 8), date(2027, 3, 10), run))
        assert cur.rowcount == 0
        with pytest.raises(psycopg.errors.ExclusionViolation):
            conn.execute(sql, (date(2027, 2, 8), date(2027, 3, 10), run))
        conn.rollback()


def test_customer_rules(settings, test_db):
    with connect(settings, "admin", test_db) as conn:
        run = insert_run(conn)
        insert_customer(conn, "C-0", run, tenure=0.0)
        insert_customer(conn, "C-5", run, tenure=5.0)
        rows = dict(conn.execute("SELECT customer_id, is_scoreable FROM customers").fetchall())
        assert rows == {"C-0": False, "C-5": True}
        with pytest.raises(psycopg.errors.CheckViolation):
            insert_customer(conn, "bad id!", run)
        conn.rollback()


def test_promote_model_archives_the_old_one_and_writes_two_events(settings, test_db):
    with connect(settings, "admin", test_db) as conn:
        insert_model_version(conn, "v9.0.0", stage="production")
        new_id = insert_model_version(conn, "v9.1.0", threshold=0.31, medium_floor=0.16)
        assert conn.execute("SELECT promote_model('v9.1.0', 'pytest', 'test')").fetchone()[0] == new_id
        stages = dict(conn.execute("SELECT version, stage::text FROM model_versions WHERE version LIKE 'v9.%'"))
        assert stages == {"v9.0.0": "archived", "v9.1.0": "production"}
        events = conn.execute(
            "SELECT step, stage, message FROM pipeline_events WHERE step = 'registry' ORDER BY event_id DESC LIMIT 2"
        ).fetchall()
        assert [e[2] for e in events][::-1] == [
            "v9.0.0 production -> archived (replaced by v9.1.0)",
            "v9.1.0 staging -> production",
        ]
        assert all(e[1] is None for e in events)
        conn.rollback()


def test_a_second_production_model_is_refused(settings, test_db):
    with connect(settings, "admin", test_db) as conn:
        insert_model_version(conn, "v9.0.0", stage="production")
        insert_model_version(conn, "v9.1.0", threshold=0.31, medium_floor=0.16)
        with pytest.raises(psycopg.errors.UniqueViolation):
            conn.execute("UPDATE model_versions SET stage = 'production', promoted_at = now() WHERE version = 'v9.1.0'")
        conn.rollback()


def test_only_a_staging_model_can_be_promoted(settings, test_db):
    with connect(settings, "admin", test_db) as conn:
        insert_model_version(conn, "v9.0.0", stage="rejected", gates_passed=False)
        with pytest.raises(psycopg.errors.RaiseException, match="only a staging model"):
            conn.execute("SELECT promote_model('v9.0.0', 'pytest', 'test')")
        conn.rollback()


def test_db_is_scoreable_equals_the_python_rule(settings, test_db):
    """customers.is_scoreable (migration 0004) and core.contract.customers.scoreable_mask are one rule."""
    import pandas as pd

    from churnguard.core.contract.customers import scoreable_mask

    cases = [(0.0, 0), (0.0, 1), (0.5, 3), (1.0, 0), (1.0, 1), (5.0, 0), (5.0, 2), (30.0, 9)]
    with connect(settings, "admin", test_db) as conn:
        run = insert_run(conn)
        for i, (tenure, orders) in enumerate(cases):
            insert_customer(conn, f"S-{i}", run, tenure=tenure, order_count=orders)
        rows = conn.execute(
            "SELECT tenure_months::float8, order_count, is_scoreable FROM customers WHERE customer_id LIKE 'S-%' "
            "ORDER BY customer_id"
        ).fetchall()
        conn.rollback()
    frame = pd.DataFrame(rows, columns=["tenure_months", "order_count", "is_scoreable"])
    assert len(frame) == len(cases)
    assert scoreable_mask(frame).tolist() == frame["is_scoreable"].tolist()
    assert frame["is_scoreable"].tolist() == [False, False, False, False, True, False, True, True]
