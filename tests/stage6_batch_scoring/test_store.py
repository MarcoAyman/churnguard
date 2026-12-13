from datetime import date

import numpy as np
import pandas as pd
import pytest

from churnguard.core.db import connect
from churnguard.stages.stage6_batch_scoring.scorer import ScoredChunk
from churnguard.stages.stage6_batch_scoring.store import (
    ELIGIBILITY_SQL,
    close_counts,
    eligible_customers,
    insert_predictions,
    insert_quarantine,
    tier_counts,
    upsert_customers,
)
from fakes import CUSTOMER_ROW
from ops_helpers import insert_model_version, insert_run

pytestmark = pytest.mark.db
JAN, FEB = date(2027, 1, 19), date(2027, 2, 18)


def _valid(ids, tenure=4.0):
    return pd.DataFrame([{"customer_id": i, **CUSTOMER_ROW, "tenure_months": tenure} for i in ids])


def test_upsert_counts_new_and_updated_then_eligibility(settings, test_db):
    with connect(settings, "app", test_db) as conn:
        mv = insert_model_version(conn)
        jan = insert_run(conn)
        assert upsert_customers(conn, jan, JAN, _valid(["S-1", "S-2"])) == (2, 0)
        assert upsert_customers(conn, jan, JAN, _valid(["S-0"], tenure=0.0)) == (1, 0)
        frame, counts = eligible_customers(conn, jan, JAN, cooldown_days=30)
        assert frame["customer_id"].tolist() == ["S-1", "S-2"]
        assert counts == {"eligible": 2, "onboarding_count": 1, "cooldown_skipped": 0}
        chunk = ScoredChunk(["S-1", "S-2"], np.array([0.4, 0.2]), [[], []], [{"imputed": []}, {"imputed": []}], 1)
        assert insert_predictions(conn, jan, mv, JAN, 0.3, 0.15, chunk) == 2
        assert tier_counts(conn, jan) == {"HIGH": 1, "MEDIUM": 1, "LOW": 0}
        close_counts(
            conn,
            jan,
            {
                "rows_received": 4,
                "rows_quarantined": 1,
                "rows_loaded": 3,
                "customers_eligible": 2,
                "customers_scored": 2,
                "onboarding_count": 1,
                "cooldown_skipped": 0,
            },
            mv,
        )
        mid = insert_run(conn)
        assert upsert_customers(conn, mid, date(2027, 2, 1), _valid(["S-1"])) == (0, 1)
        _, counts = eligible_customers(conn, mid, date(2027, 2, 1), cooldown_days=30)
        assert counts == {"eligible": 0, "onboarding_count": 0, "cooldown_skipped": 1}
        feb = insert_run(conn)
        upsert_customers(conn, feb, FEB, _valid(["S-1"]))
        frame, _ = eligible_customers(conn, feb, FEB, cooldown_days=30)
        assert frame["customer_id"].tolist() == ["S-1"]
        conn.rollback()


def test_quarantine_rows_keep_their_checks(settings, test_db):
    with connect(settings, "app", test_db) as conn:
        run = insert_run(conn)
        q = pd.DataFrame(
            {
                "row_number": [5],
                "customer_id": ["BAD-1"],
                "raw_record": [{"city_tier": 4}],
                "failed_checks": [[{"column": "city_tier", "check": "range", "value": "4"}]],
            }
        )
        assert insert_quarantine(conn, run, q) == 1
        row = conn.execute("SELECT failed_checks FROM quarantine_rows WHERE batch_run_id = %s", (run,)).fetchone()[0]
        assert row == [{"column": "city_tier", "check": "range", "value": "4"}]
        conn.rollback()


def test_eligibility_sql_names_its_parameters():
    for name in ("%(batch_run_id)s", "%(as_of_date)s", "%(cooldown_days)s", "v_customer_ml_features"):
        assert name in ELIGIBILITY_SQL
