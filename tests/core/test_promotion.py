import pytest

from churnguard.core.db import connect
from churnguard.core.registry import PromotionError, production_row, promote
from ops_helpers import insert_model_version

pytestmark = pytest.mark.db


def test_production_row_and_promote(settings, test_db):
    with connect(settings, "admin", test_db) as conn:
        conn.execute("UPDATE model_versions SET stage = 'archived', archived_at = now() WHERE stage = 'production'")
        assert production_row(conn) is None
        mv = insert_model_version(conn, "v9.0.0")
        assert promote(conn, "v9.0.0", "pytest", "test", commit=False) == mv
        row = production_row(conn)
        assert row["version"] == "v9.0.0" and row["decision_threshold"] == 0.3
        assert row["metrics"]["test_scoreable"]["recall"] == 0.72
        with pytest.raises(PromotionError, match="only a staging model"):
            promote(conn, "v9.0.0", "pytest", "again", commit=False)
        conn.rollback()
