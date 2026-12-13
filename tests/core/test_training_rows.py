import math

import pytest

from churnguard.core.training_rows import (
    FRAME_COLUMNS,
    TrainingRowsMismatch,
    assign_split,
    coerce_frame,
    content_sha256,
    ordered_splits,
    stratified_split,
    to_records,
)
from fakes import synthetic_customers

SPLIT = {"train": 0.70, "val": 0.15, "test": 0.15, "seed": 42}


def test_split_sizes_and_stratification():
    parts = stratified_split(synthetic_customers(), SPLIT)
    assert [len(parts[s]) for s in ("train", "val", "test")] == [700, 150, 150]
    churners = [int(parts[s]["churn"].sum()) for s in ("train", "val", "test")]
    assert sum(churners) == 160 and all(abs(c - e) <= 1 for c, e in zip(churners, [112, 24, 24], strict=True))
    ids = list(parts["train"]["customer_id"])
    assert ids != sorted(ids)  # the shuffled order is the point (section 0.3)


def test_assign_split_labels_every_row_in_id_order():
    frame = assign_split(synthetic_customers(), SPLIT)
    assert list(frame.columns) == list(FRAME_COLUMNS)
    assert frame["customer_id"].is_monotonic_increasing
    assert frame["split"].value_counts().to_dict() == {"train": 700, "val": 150, "test": 150}


def test_ordered_splits_recovers_the_split_order_from_any_row_order():
    base = synthetic_customers()
    expected = stratified_split(base, SPLIT)
    shuffled = assign_split(base, SPLIT).sample(frac=1.0, random_state=7)
    parts = ordered_splits(shuffled, SPLIT)
    for name in ("train", "val", "test"):
        assert list(parts[name]["customer_id"]) == list(expected[name]["customer_id"])
        assert "split" not in parts[name].columns


def test_ordered_splits_refuses_labels_it_cannot_reproduce():
    frame = assign_split(synthetic_customers(), SPLIT)
    i = frame.index[frame["split"] == "train"][0]
    frame.loc[i, "split"] = "val"
    with pytest.raises(TrainingRowsMismatch, match="make reset-training-data"):
        ordered_splits(frame, SPLIT)


def test_content_hash_ignores_row_order_but_not_values():
    frame = assign_split(synthetic_customers(), SPLIT)
    assert content_sha256(frame) == content_sha256(frame.sample(frac=1.0, random_state=3))
    changed = frame.copy()
    changed.loc[0, "cashback_amount"] += 0.01
    assert content_sha256(changed) != content_sha256(frame)


def test_to_records_uses_db_types():
    frame = coerce_frame(assign_split(synthetic_customers(n=20, churners=4), SPLIT))
    frame.loc[0, "order_count"] = math.nan
    rec = to_records(frame, "a" * 64)[0]
    assert rec[0] == "a" * 64 and rec[1] == 50001 and rec[3] in (True, False)
    assert isinstance(rec[5], int)  # city_tier
    assert rec[11] is None  # order_count NaN -> NULL
    assert rec[-1] is False  # complain 0 -> false
