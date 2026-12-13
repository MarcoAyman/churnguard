"""The outcomes file contract (STAGE_PIPELINE_PLAN.md 5.7): customer_id, churn_date (date or empty),
observed_through (date). A missing column rejects the file; a failing row goes to quarantine_rows."""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from datetime import date

import pandas as pd

from churnguard.core.contract.customers_schema import ID_PATTERN

OUTCOME_COLUMNS = ("customer_id", "churn_date", "observed_through")
VALID_COLUMNS = [*OUTCOME_COLUMNS, "row_number"]  # row_number: the file line, for a later known_customer check
QUARANTINE_COLUMNS = ["row_number", "customer_id", "raw_record", "failed_checks"]
_ID = re.compile(ID_PATTERN)
_INVALID = "invalid"


@dataclass
class OutcomeContract:
    valid: pd.DataFrame  # customer_id, churn_date (date | None), observed_through (date), row_number
    quarantined: pd.DataFrame  # row_number, customer_id, raw_record, failed_checks (same shape as stage 6)
    missing: list[str] = field(default_factory=list)
    extra: list[str] = field(default_factory=list)

    @property
    def failures_per_check(self) -> dict[str, int]:
        counts: dict[str, int] = {}
        for checks in self.quarantined["failed_checks"]:
            for key in sorted({f"{c['column']}:{c['check']}" for c in checks}):
                counts[key] = counts.get(key, 0) + 1
        return counts


def _blank(value) -> bool:
    return value is None or (isinstance(value, float) and pd.isna(value)) or str(value).strip() == ""


def _date(value) -> date | None | str:
    if _blank(value):
        return None
    try:
        return date.fromisoformat(str(value).strip())
    except ValueError:
        return _INVALID


def validate_outcomes(raw: pd.DataFrame) -> OutcomeContract:
    missing = [c for c in OUTCOME_COLUMNS if c not in raw.columns]
    extra = [c for c in raw.columns if c not in OUTCOME_COLUMNS]
    empty = pd.DataFrame(columns=QUARANTINE_COLUMNS)
    if missing:
        return OutcomeContract(pd.DataFrame(columns=VALID_COLUMNS), empty, missing, extra)
    good, bad = [], []
    for i, row in raw.reset_index(drop=True).iterrows():
        cid = None if _blank(row["customer_id"]) else str(row["customer_id"])
        churn, through = _date(row["churn_date"]), _date(row["observed_through"])
        checks = []
        if cid is None or not _ID.fullmatch(cid):
            checks.append({"column": "customer_id", "check": "id_pattern", "value": cid})
        if churn == _INVALID:
            checks.append({"column": "churn_date", "check": "date", "value": str(row["churn_date"])})
        if through in (None, _INVALID):
            checks.append({"column": "observed_through", "check": "date", "value": str(row["observed_through"])})
        if checks:
            bad.append(
                {
                    "row_number": i + 2,
                    "customer_id": cid,
                    "raw_record": {k: (None if _blank(v) else str(v)) for k, v in row.items()},
                    "failed_checks": checks,
                }
            )
        else:
            good.append({"customer_id": cid, "churn_date": churn, "observed_through": through, "row_number": i + 2})
    valid = pd.DataFrame(good, columns=VALID_COLUMNS)
    return OutcomeContract(valid, pd.DataFrame(bad, columns=QUARANTINE_COLUMNS) if bad else empty, missing, extra)
