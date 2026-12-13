"""One closed 30-day window per outcome row (RESTRUCTURE_PLAN.md 6.5). Linked: the customer's latest prediction
whose window has closed (as_of + 30 <= observed_through) and has no outcome yet; the window is
[as_of, as_of + 30). Unlinked (ONBOARDING, never scored): [observed_through - 30, observed_through)."""

from __future__ import annotations

from datetime import date, timedelta

import pandas as pd

LINK_SQL = """SELECT DISTINCT ON (p.customer_id) p.customer_id, p.prediction_id, p.as_of_date
FROM predictions p
LEFT JOIN customer_outcomes o ON o.prediction_id = p.prediction_id
WHERE p.customer_id = ANY(%(ids)s) AND o.outcome_id IS NULL
  AND p.as_of_date + %(window_days)s <= %(observed_through)s
ORDER BY p.customer_id, p.as_of_date DESC"""
WINDOW_COLUMNS = ["customer_id", "prediction_id", "window_start", "window_end", "churned", "churn_date"]


def window_for(
    *, prediction_as_of: date | None, observed_through: date, window_days: int, churn_date: date | None
) -> tuple[date, date, bool, date | None]:
    start = prediction_as_of if prediction_as_of is not None else observed_through - timedelta(days=window_days)
    end = start + timedelta(days=window_days)
    churned = churn_date is not None and start <= churn_date < end
    return start, end, churned, churn_date if churned else None


def build_windows(conn, outcomes: pd.DataFrame, window_days: int) -> tuple[pd.DataFrame, pd.DataFrame]:
    """(windows, unknown): windows has customer_id, prediction_id, window_start, window_end, churned, churn_date;
    unknown lists rows whose customer_id is not in `customers` (they go to quarantine)."""
    ids = outcomes["customer_id"].tolist()
    known = {r[0] for r in conn.execute("SELECT customer_id FROM customers WHERE customer_id = ANY(%s)", (ids,))}
    rows, unknown = [], []
    for through, group in outcomes.groupby("observed_through", sort=True):
        params = {"ids": group["customer_id"].tolist(), "window_days": window_days, "observed_through": through}
        links = {r[0]: (r[1], r[2]) for r in conn.execute(LINK_SQL, params)}
        for row in group.itertuples(index=False):
            if row.customer_id not in known:
                unknown.append(row.customer_id)
                continue
            prediction_id, as_of = links.get(row.customer_id, (None, None))
            start, end, churned, churn_date = window_for(
                prediction_as_of=as_of, observed_through=through, window_days=window_days, churn_date=row.churn_date
            )
            rows.append(
                {
                    "customer_id": row.customer_id,
                    "prediction_id": prediction_id,
                    "window_start": start,
                    "window_end": end,
                    "churned": churned,
                    "churn_date": churn_date,
                }
            )
    return pd.DataFrame(rows, columns=WINDOW_COLUMNS), pd.DataFrame({"customer_id": unknown})
