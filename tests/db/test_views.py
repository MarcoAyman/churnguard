from datetime import date

import psycopg
import pytest

from churnguard.core.db import connect
from ops_helpers import insert_customer, insert_model_version, insert_run

pytestmark = pytest.mark.db
VIEWS = (
    "v_customer_ml_features",
    "v_customer_latest_risk",
    "v_top_at_risk",
    "v_churn_trend",
    "v_cohort_performance",
    "v_prediction_lineage",
)
NEW_TABLES = ("customers", "quarantine_rows", "predictions", "customer_outcomes", "monitor_results")


def _predict(conn, run, cid, mv, p, as_of):
    return conn.execute(
        "INSERT INTO predictions (batch_run_id, customer_id, model_version_id, as_of_date, churn_probability, "
        "threshold_used, medium_floor_used, shap_top_reasons, features_snapshot) VALUES (%s, %s, %s, %s, %s, 0.3, "
        "0.15, '[]', '{}') RETURNING prediction_id",
        (run, cid, mv, as_of, p),
    ).fetchone()[0]


def test_six_views_exist(settings, test_db):
    with connect(settings, "admin", test_db) as conn:
        names = {r[0] for r in conn.execute("SELECT viewname FROM pg_views WHERE schemaname = 'public'")}
    assert set(VIEWS) <= names


def test_latest_risk_onboarding_and_top_at_risk(settings, test_db):
    with connect(settings, "admin", test_db) as conn:
        mv = insert_model_version(conn)
        run = insert_run(conn)
        insert_customer(conn, "T-new", run, tenure=0.0)
        insert_customer(conn, "T-a", run)
        insert_customer(conn, "T-b", run)
        earlier = insert_run(conn)  # one prediction per (run, customer): the older score comes from another run
        _predict(conn, earlier, "T-a", mv, 0.10, date(2026, 12, 20))
        _predict(conn, run, "T-a", mv, 0.40, date(2027, 1, 19))
        _predict(conn, run, "T-b", mv, 0.20, date(2027, 1, 19))
        tiers = dict(
            conn.execute(
                "SELECT customer_id, risk_tier::text FROM v_customer_latest_risk WHERE customer_id LIKE 'T-%'"
            ).fetchall()
        )
        assert tiers == {"T-new": "ONBOARDING", "T-a": "HIGH", "T-b": "MEDIUM"}
        top = conn.execute(
            "SELECT rank, customer_id FROM v_top_at_risk WHERE customer_id LIKE 'T-%' ORDER BY rank"
        ).fetchall()
        assert [r[1] for r in top] == ["T-a", "T-b"]
        conn.rollback()


def test_ml_features_carries_cooldown_inputs(settings, test_db):
    with connect(settings, "admin", test_db) as conn:
        mv = insert_model_version(conn)
        run = insert_run(conn)
        insert_customer(conn, "F-1", run)
        _predict(conn, run, "F-1", mv, 0.2, date(2027, 1, 19))
        row = conn.execute(
            "SELECT last_scored_as_of, is_scoreable, last_seen_run_id::text FROM "
            "v_customer_ml_features WHERE customer_id = 'F-1'"
        ).fetchone()
        assert row == (date(2027, 1, 19), True, run)
        conn.rollback()


def test_cohort_performance_counts(settings, test_db):
    with connect(settings, "admin", test_db) as conn:
        mv = insert_model_version(conn)
        run = insert_run(conn)
        labels = insert_run(conn, "labels")
        for cid, p, churned in (("P-1", 0.9, True), ("P-2", 0.9, False), ("P-3", 0.1, True), ("P-4", 0.1, False)):
            insert_customer(conn, cid, run)
            pid = _predict(conn, run, cid, mv, p, date(2027, 1, 19))
            conn.execute(
                "INSERT INTO customer_outcomes (customer_id, prediction_id, window_start, window_end, churned, "
                "churn_date, source, observed_at, labels_batch_run_id) VALUES (%s, %s, '2027-01-19', '2027-02-18', "
                "%s, %s, 'simulated', now(), %s)",
                (cid, pid, churned, date(2027, 1, 30) if churned else None, labels),
            )
        row = conn.execute(
            'SELECT n_labelled, n_churned, tp, fp, fn, tn, recall, "precision", business_cost_eur '
            "FROM v_cohort_performance WHERE cohort_batch_run_id = %s",
            (run,),
        ).fetchone()
        assert row[:6] == (4, 2, 1, 1, 1, 1)
        assert row[6] == 0.5 and row[7] == 0.5 and float(row[8]) == 165.0
        conn.rollback()


def test_read_role_reads_everything_and_writes_nothing(settings, test_db):
    with connect(settings, "read", test_db) as conn:
        for name in (*NEW_TABLES, *VIEWS):
            conn.execute(f"SELECT count(*) FROM {name}")
        with pytest.raises(psycopg.errors.InsufficientPrivilege):
            conn.execute("DELETE FROM customers")
        conn.rollback()


def test_app_role_can_upsert_customers(settings, test_db):
    with connect(settings, "app", test_db) as conn:
        run = insert_run(conn)
        insert_customer(conn, "A-1", run)
        conn.execute("UPDATE customers SET is_active = false, deactivated_at = now() WHERE customer_id = 'A-1'")
        conn.rollback()
