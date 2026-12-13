"""Stage 1 cleaning steps on the raw frame (raw column names until to_canonical).

Ports of AGENTIC/cleaning/cleaner.py (aliases 51-63, clip 77-87, reject 88-98, canonical frame 110-140) and
AUDIT/common.py:42-46 (pg_numeric). Imputation is NOT here: stage 3 imputes on the train split only.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from decimal import Decimal

import pandas as pd

# Canonical columns stored as integers (the rest of the numerics are floats).
CANONICAL_INTS = ("city_tier", "complain", "number_of_address", "number_of_device_registered", "satisfaction_score")


class UnmappedValue(ValueError):
    """A text value that is neither an allowed level nor a known alias."""


def check_schema(raw: pd.DataFrame, expected: Sequence[str]) -> None:
    """Raise ValueError('missing: A, B; unexpected: C') when the columns differ from `expected` (order ignored)."""
    have = list(raw.columns)
    missing = [c for c in expected if c not in have]
    unexpected = [c for c in have if c not in expected]
    parts = []
    if missing:
        parts.append("missing: " + ", ".join(missing))
    if unexpected:
        parts.append("unexpected: " + ", ".join(map(str, unexpected)))
    if parts:
        raise ValueError("; ".join(parts))


def inspect_raw(raw: pd.DataFrame, id_col: str, text_columns: Sequence[str]) -> dict:
    """{'rows', 'duplicate_ids', 'nulls': {col: n>0}, 'levels': {col: {value: count}}}."""
    return {
        "rows": int(len(raw)),
        "duplicate_ids": int(raw[id_col].duplicated().sum()),
        "nulls": {c: int(n) for c, n in raw.isna().sum().items() if n > 0},
        "levels": {c: {str(k): int(v) for k, v in raw[c].value_counts().items()} for c in text_columns},
    }


def dedupe_id(raw: pd.DataFrame, id_col: str) -> tuple[pd.DataFrame, int]:
    """Drop repeated ids, keeping the first row. Returns (frame, rows removed)."""
    kept = raw.drop_duplicates(subset=[id_col], keep="first")
    return kept, len(raw) - len(kept)


def normalise_aliases(
    raw: pd.DataFrame, aliases: Mapping[str, Mapping[str, str]], allowed: Mapping[str, Sequence[str]]
) -> tuple[pd.DataFrame, list[dict]]:
    """Map aliases (config order: column, then alias), one record {'column','from','to','rows'} per alias.
    Then every value of every `allowed` column must be allowed; else UnmappedValue('Gender: 'Robot' (1 rows)')."""
    df = raw.copy()
    records: list[dict] = []
    for col, alias_map in aliases.items():
        before = df[col]
        for src, dst in alias_map.items():
            records.append({"column": col, "from": src, "to": dst, "rows": int((before == src).sum())})
        df[col] = before.replace(dict(alias_map))
    problems = []
    for col, levels in allowed.items():
        values = df[col]
        bad = values[values.notna() & ~values.isin(list(levels))]
        for value, n in bad.value_counts(sort=False).items():
            problems.append(f"{col}: {value!r} ({int(n)} rows)")
    if problems:
        raise UnmappedValue("; ".join(problems))
    return df, records


def clip_ranges(df: pd.DataFrame, clip: Mapping[str, Sequence[float]]) -> tuple[pd.DataFrame, list[dict]]:
    """Clip each column to [lo, hi] (NaN stays NaN). One record {'column','lo','hi','rows'} per column, config order."""
    out = df.copy()
    records: list[dict] = []
    for col, (lo, hi) in clip.items():
        if col not in out.columns:
            continue
        n = int(((out[col] < lo) | (out[col] > hi)).sum())
        if n:
            out[col] = out[col].clip(lower=lo, upper=hi)
        records.append({"column": col, "lo": lo, "hi": hi, "rows": n})
    return out, records


def reject_rows(
    df: pd.DataFrame, id_col: str, label_col: str, label_values: Sequence[int]
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """(kept, rejected). rejected = the dropped rows plus a 'reason' column: 'null id', 'null label' or
    'label not in [0, 1]' (first reason that applies)."""
    reason = pd.Series([None] * len(df), index=df.index, dtype=object)
    bad_label = df[label_col].notna() & ~df[label_col].isin(list(label_values))
    reason[bad_label] = f"label not in {list(label_values)}"
    reason[df[label_col].isna()] = "null label"
    reason[df[id_col].isna()] = "null id"
    mask = reason.isna()
    rejected = df[~mask].copy()
    rejected["reason"] = reason[~mask]
    return df[mask].copy(), rejected


def pg_numeric(v: float, scale: str) -> float:
    """AUDIT/common.py:42-46: round like Postgres numeric(.., scale) does, so the DB round trip is exact."""
    if v != v:
        return v
    return float(Decimal(repr(float(v))).quantize(Decimal(scale)))


def to_canonical(df: pd.DataFrame, mapping: Mapping) -> pd.DataFrame:
    """customer_id, the 18 canonical columns in mapping order, churn; sorted by customer_id; RangeIndex.
    Ints for id, churn, city_tier, complain, number_of_address, number_of_device_registered, satisfaction_score;
    floats for the other numerics; `mapping['db_scale']` columns rounded with pg_numeric."""
    columns = dict(mapping["columns"])
    cols = [mapping["id"], *columns, mapping["label"]]
    frame = df[cols].rename(columns={**columns, mapping["id"]: "customer_id", mapping["label"]: "churn"})
    frame = frame.sort_values("customer_id", kind="stable").reset_index(drop=True)
    text = set(mapping["text"])
    for col in frame.columns:
        if col in ("customer_id", "churn", *CANONICAL_INTS):
            frame[col] = frame[col].astype("int64")
        elif col not in text:
            frame[col] = frame[col].astype("float64")
    for col, scale in mapping["db_scale"].items():
        frame[col] = [pg_numeric(v, scale) for v in frame[col]]
    return frame


def exact_pairs(frame: pd.DataFrame) -> int:
    """Rows that equal an earlier row on every column except customer_id (NaN equals NaN):
    int(frame.drop(columns='customer_id').duplicated().sum())."""
    return int(frame.drop(columns="customer_id").duplicated().sum())
