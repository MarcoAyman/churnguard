"""The customer contract as a Pandera schema, built from the rule table in core/contract/customers.py (one
source of rules). Live data adds two rules: tenure_months and order_count are gate fields and must not be
null, and customer_id must match the DB pattern and be unique within a file."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass

import pandas as pd
import pandera.pandas as pa
from pandera.errors import SchemaErrors

from churnguard.core.contract.customers import INPUT_COLUMNS, INTEGER_COLUMNS, NULLABLE, RANGES, TEXT_ALLOWED

ID_COLUMN = "customer_id"
ID_PATTERN = r"^[A-Za-z0-9_-]{1,40}$"
GATE_COLUMNS = ("tenure_months", "order_count")
CHECK_NAMES = {"not_nullable": "not_null", "field_uniqueness": "unique"}
# Pandera reports built-in checks by their call text ("in_range(1, 3)"), not by name=; map by prefix.
CHECK_PREFIXES = (
    ("coerce_dtype", "numeric"),
    ("in_range", "range"),
    ("isin", "allowed"),
    ("str_matches", "id_pattern"),
)


def REQUIRED_RAW(mapping: Mapping) -> list[str]:  # noqa: N802 (reads like the constant it stands for)
    """Raw column names a landed customers file must have: the id, then the 18 inputs in mapping order."""
    return [mapping["id"], *mapping["columns"]]


def to_canonical(raw: pd.DataFrame, mapping: Mapping, aliases: Mapping) -> tuple[pd.DataFrame, list[str], list[str]]:
    """Rename raw columns by the mapping and apply the stage 1 aliases (keyed by raw column).
    Returns (frame with customer_id + present inputs, missing raw columns, extra raw columns)."""
    required = REQUIRED_RAW(mapping)
    missing = [c for c in required if c not in raw.columns]
    extra = [c for c in raw.columns if c not in required]
    frame = raw[[c for c in required if c in raw.columns]].copy()
    for column, table in aliases.items():
        if column in frame.columns:
            frame[column] = frame[column].replace(table)
    frame = frame.rename(columns={mapping["id"]: ID_COLUMN, **mapping["columns"]}).reset_index(drop=True)
    if ID_COLUMN in frame.columns:
        frame[ID_COLUMN] = frame[ID_COLUMN].astype("string").astype(object)
    return frame, missing, extra


def customer_schema() -> pa.DataFrameSchema:
    columns: dict[str, pa.Column] = {
        ID_COLUMN: pa.Column(str, pa.Check.str_matches(ID_PATTERN, name="id_pattern"), nullable=False, unique=True),
    }
    for col in INPUT_COLUMNS:
        if col in TEXT_ALLOWED:
            columns[col] = pa.Column(str, pa.Check.isin(list(TEXT_ALLOWED[col]), name="allowed"), nullable=False)
            continue
        lo, hi = RANGES[col]
        checks = [pa.Check.in_range(lo, hi, name="range")]
        if col in INTEGER_COLUMNS:
            checks.append(pa.Check(lambda s: s == s.round(), name="integer"))
        columns[col] = pa.Column(float, checks, nullable=col in NULLABLE and col not in GATE_COLUMNS, coerce=True)
    return pa.DataFrameSchema(columns, strict=False)


def unseen_levels(frame: pd.DataFrame) -> dict[str, dict[str, int]]:
    """Text values outside the allowed levels (after aliases), counted on every received row."""
    out: dict[str, dict[str, int]] = {}
    for col, allowed in TEXT_ALLOWED.items():
        if col not in frame.columns:
            continue
        values = frame[col].dropna()
        counts = values[~values.isin(allowed)].astype(str).value_counts()
        if len(counts):
            out[col] = {str(k): int(v) for k, v in counts.sort_index().items()}
    return out


@dataclass
class ContractResult:
    valid: pd.DataFrame  # customer_id + 18 inputs, coerced, original row order
    quarantined: pd.DataFrame  # row_number, customer_id, raw_record, failed_checks
    failures_per_check: dict[str, int]  # "column:check" -> rows


def _check_name(raw: str) -> str:
    for prefix, name in CHECK_PREFIXES:
        if raw.startswith(prefix):
            return name
    return CHECK_NAMES.get(raw, raw)


def validate_customers(frame: pd.DataFrame) -> ContractResult:
    """Run the schema lazily; every failing row goes to quarantine with all its failed checks.
    row_number is the line in the source file (header is line 1)."""
    schema = customer_schema()
    cols = [ID_COLUMN, *INPUT_COLUMNS]
    try:
        valid = schema.validate(frame[cols], lazy=True)
        return ContractResult(
            valid, pd.DataFrame(columns=["row_number", "customer_id", "raw_record", "failed_checks"]), {}
        )
    except SchemaErrors as exc:
        cases = exc.failure_cases.dropna(subset=["index"])
    per_row: dict[int, list[dict]] = {}
    for case in cases.itertuples(index=False):
        value = case.failure_case
        per_row.setdefault(int(case.index), []).append(
            {
                "column": case.column,
                "check": _check_name(str(case.check)),
                "value": None if pd.isna(value) else str(value),
            }
        )
    bad = sorted(per_row)
    quarantined = pd.DataFrame(
        {
            "row_number": [i + 2 for i in bad],
            "customer_id": [None if pd.isna(frame.at[i, ID_COLUMN]) else str(frame.at[i, ID_COLUMN]) for i in bad],
            "raw_record": [{k: (None if pd.isna(v) else v) for k, v in frame.loc[i, cols].items()} for i in bad],
            "failed_checks": [per_row[i] for i in bad],
        }
    )
    counts: dict[str, int] = {}
    for checks in per_row.values():
        for key in sorted({f"{c['column']}:{c['check']}" for c in checks}):
            counts[key] = counts.get(key, 0) + 1
    valid = schema.validate(frame.loc[~frame.index.isin(bad), cols], lazy=True)
    return ContractResult(valid, quarantined, counts)
