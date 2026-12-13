import pytest

from churnguard.core.training_rows import (
    TrainingRowsMismatch,
    assign_split,
    coerce_frame,
    content_sha256,
    insert_or_verify,
    load_frame,
)
from fakes import synthetic_customers

pytestmark = pytest.mark.db
SPLIT = {"train": 0.70, "val": 0.15, "test": 0.15, "seed": 42}


@pytest.fixture
def conn(settings, test_db):
    from churnguard.core.db import connect

    with connect(settings, "app", test_db) as c:
        yield c


def test_insert_then_verify_then_refuse(conn):
    frame = assign_split(synthetic_customers(n=40, churners=8), SPLIT)
    frame.loc[0, "cashback_amount"] = 235.91
    assert insert_or_verify(conn, frame, "1" * 64) == (40, 40)
    conn.commit()
    assert insert_or_verify(conn, frame, "1" * 64) == (0, 40)
    changed = frame.copy()
    changed.loc[1, "cashback_amount"] = 1.0
    with pytest.raises(TrainingRowsMismatch, match="make reset-training-data"):
        insert_or_verify(conn, changed, "1" * 64)


def test_round_trip_is_exact(conn):
    frame = assign_split(synthetic_customers(n=30, churners=6, seed=5), SPLIT)
    insert_or_verify(conn, frame, "2" * 64)
    conn.commit()
    back = load_frame(conn, "2" * 64)
    assert back.equals(coerce_frame(frame))
    assert content_sha256(back) == content_sha256(frame)
