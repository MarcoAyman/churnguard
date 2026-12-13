"""training_rows: the 70/15/15 split, the content hash, insert-or-verify and the split ORDER.

training_rows stores only the split label. Model results depend on the row order inside the train split
(section 0.3 of the plan), so ordered_splits() re-derives that order with the same two train_test_split
calls and checks it against the stored labels.
"""

from __future__ import annotations

from collections.abc import Mapping
from decimal import Decimal

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split

from churnguard.core.contract.customers import INPUT_COLUMNS
from churnguard.core.hashing import rows_sha256

FRAME_COLUMNS: tuple[str, ...] = ("customer_id", *INPUT_COLUMNS, "churn", "split")
INT_COLUMNS = (
    "customer_id",
    "city_tier",
    "number_of_address",
    "number_of_device_registered",
    "satisfaction_score",
    "complain",
    "churn",
)
SMALLINT_NULLABLE = ("order_count", "day_since_last_order", "coupon_used")
TEXT_COLUMNS = ("gender", "marital_status", "preferred_payment_mode", "preferred_login_device", "preferred_order_cat")
SPLITS = ("train", "val", "test")
# DB column order of training_rows (dataset_sha256 first, loaded_at last and defaulted).
DB_COLUMNS = (
    "dataset_sha256",
    "source_row_id",
    "split",
    "churned",
    "gender",
    "city_tier",
    "marital_status",
    "preferred_payment_mode",
    "preferred_login_device",
    "preferred_order_cat",
    "tenure_months",
    "order_count",
    "day_since_last_order",
    "hour_spend_on_app",
    "number_of_address",
    "number_of_device_registered",
    "coupon_used",
    "cashback_amount",
    "order_amount_hike_from_last_year",
    "warehouse_to_home",
    "satisfaction_score",
    "complain",
)


class TrainingRowsMismatch(RuntimeError):
    """Stored training_rows differ from what this code and data produce."""


def coerce_frame(frame: pd.DataFrame) -> pd.DataFrame:
    """FRAME_COLUMNS in order, RangeIndex, fixed dtypes: ints int64, text object, other numerics float64."""
    out = frame.loc[:, list(FRAME_COLUMNS)].reset_index(drop=True).copy()
    for col in FRAME_COLUMNS:
        if col in INT_COLUMNS:
            out[col] = out[col].astype("int64")
        elif col in TEXT_COLUMNS or col == "split":
            out[col] = out[col].astype(object)
        else:
            out[col] = out[col].astype("float64")
    return out


def content_sha256(frame: pd.DataFrame) -> str:
    """Order-independent hash of the rows (sorted by customer_id first)."""
    coerced = coerce_frame(frame).sort_values("customer_id", kind="stable")
    return rows_sha256(coerced, FRAME_COLUMNS)


def stratified_split(frame: pd.DataFrame, split: Mapping) -> dict[str, pd.DataFrame]:
    """Port of AGENTIC/training/policy.py:30-37 (StratifiedSplitter). Input: rows without `split`.

    The frame is sorted by customer_id first; the returned frames keep train_test_split's shuffled order.
    """
    base = frame.drop(columns=["split"], errors="ignore").sort_values("customer_id", kind="stable")
    base = base.reset_index(drop=True)
    seed = int(split["seed"])
    rest, test = train_test_split(base, test_size=split["test"], stratify=base["churn"], random_state=seed)
    train, val = train_test_split(
        rest, test_size=split["val"] / (split["train"] + split["val"]), stratify=rest["churn"], random_state=seed
    )
    return {
        "train": train.reset_index(drop=True),
        "val": val.reset_index(drop=True),
        "test": test.reset_index(drop=True),
    }


def assign_split(frame: pd.DataFrame, split: Mapping) -> pd.DataFrame:
    parts = stratified_split(frame, split)
    labels = {cid: name for name in SPLITS for cid in parts[name]["customer_id"]}
    out = frame.drop(columns=["split"], errors="ignore").sort_values("customer_id", kind="stable").copy()
    out["split"] = out["customer_id"].map(labels)
    return coerce_frame(out)


def ordered_splits(frame: pd.DataFrame, split: Mapping) -> dict[str, pd.DataFrame]:
    """The three splits in split order (without the split column), after checking the stored labels."""
    coerced = coerce_frame(frame)
    parts = stratified_split(coerced, split)
    stored = dict(zip(coerced["customer_id"], coerced["split"], strict=True))
    for name in SPLITS:
        wrong = [cid for cid in parts[name]["customer_id"] if stored[cid] != name]
        if wrong:
            raise TrainingRowsMismatch(
                f"training_rows split labels differ from the seed {split['seed']} split ({len(wrong)} rows, first "
                f"customer {wrong[0]}): run `make reset-training-data`, then `make train`"
            )
    return {name: coerce_frame(parts[name].assign(split=name)).drop(columns="split") for name in SPLITS}


def _cell(value: object) -> object:
    if isinstance(value, float | np.floating) and value != value:
        return None
    if isinstance(value, np.integer):
        return int(value)
    if isinstance(value, np.floating):
        return float(value)
    return value


def to_records(frame: pd.DataFrame, dataset_sha256: str) -> list[tuple]:
    """Rows as tuples in DB_COLUMNS order: smallints as int, NaN as None, churn and complain as bool."""
    f = coerce_frame(frame)
    out = []
    for row in f.itertuples(index=False):
        r = row._asdict()
        values = [dataset_sha256, int(r["customer_id"]), r["split"], bool(r["churn"])]
        for col in DB_COLUMNS[4:]:
            v = _cell(r[col])
            if col == "complain":
                v = bool(v)
            elif col in SMALLINT_NULLABLE and v is not None:
                v = int(v)
            values.append(v)
        out.append(tuple(values))
    return out


def load_frame(conn, dataset_sha256: str) -> pd.DataFrame:
    """All training_rows of a dataset as a coerced frame, ORDER BY source_row_id."""
    cols = ", ".join(c if c not in TEXT_COLUMNS and c != "split" else f"{c}::text" for c in DB_COLUMNS[1:])
    rows = conn.execute(
        f"SELECT {cols} FROM training_rows WHERE dataset_sha256 = %s ORDER BY source_row_id", (dataset_sha256,)
    ).fetchall()
    frame = pd.DataFrame(rows, columns=list(DB_COLUMNS[1:]))
    frame = frame.rename(columns={"source_row_id": "customer_id", "churned": "churn"})
    for col in frame.columns:
        frame[col] = [float(v) if isinstance(v, Decimal) else v for v in frame[col]]
    frame["churn"] = frame["churn"].astype(int)
    frame["complain"] = frame["complain"].astype(int)
    for col in SMALLINT_NULLABLE:
        frame[col] = pd.to_numeric(frame[col], errors="coerce").astype("float64")
    return coerce_frame(frame)


def insert_or_verify(conn, frame: pd.DataFrame, dataset_sha256: str) -> tuple[int, int]:
    """(rows_written, verified_rows). Writes with COPY when the dataset has no rows yet; otherwise compares
    the content hash and refuses a difference. Always reads back and compares. Caller commits."""
    expected = content_sha256(frame)
    existing = conn.execute(
        "SELECT count(*) FROM training_rows WHERE dataset_sha256 = %s", (dataset_sha256,)
    ).fetchone()[0]
    written = 0
    if existing == 0:
        with conn.cursor().copy(f"COPY training_rows ({', '.join(DB_COLUMNS)}) FROM STDIN") as copy:
            for record in to_records(frame, dataset_sha256):
                copy.write_row(record)
        written = len(frame)
    back = load_frame(conn, dataset_sha256)
    got = content_sha256(back)
    if got != expected:
        raise TrainingRowsMismatch(
            f"training_rows for dataset {dataset_sha256[:8]} hold different rows (content sha256 {got[:8]}, this "
            f"run {expected[:8]}): run `make reset-training-data`, then `make train`"
        )
    return written, len(back)


def dataset_in_use(conn) -> str:
    """dataset_sha256 of the production model (model_versions.data_source_sha256), else the only dataset in
    training_rows. Refuses to guess between several."""
    row = conn.execute("SELECT data_source_sha256 FROM model_versions WHERE stage = 'production'").fetchone()
    if row is not None:
        return row[0]
    found = [r[0] for r in conn.execute("SELECT DISTINCT dataset_sha256 FROM training_rows")]
    if len(found) != 1:
        raise TrainingRowsMismatch(f"expected one dataset in training_rows, found {len(found)}")
    return found[0]
