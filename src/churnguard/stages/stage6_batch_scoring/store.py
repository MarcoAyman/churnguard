"""Stage 6 database writes and reads. Every write runs on the stage's one data transaction (the caller
commits), so a failed run leaves nothing half written (STAGE_PIPELINE_PLAN.md 7.5)."""

from __future__ import annotations

from collections.abc import Mapping
from datetime import date

import pandas as pd
from psycopg.types.json import Jsonb

from churnguard.core.contract.customers import INPUT_COLUMNS
from churnguard.core.manifest import to_jsonable
from churnguard.stages.stage6_batch_scoring.scorer import ScoredChunk

ENUM_CAST = {
    "gender": "gender",
    "marital_status": "marital_status",
    "preferred_payment_mode": "payment_mode",
    "preferred_login_device": "login_device",
    "preferred_order_cat": "order_category",
}
INPUT_LIST = ", ".join(INPUT_COLUMNS)

ELIGIBILITY_SQL = f"""SELECT customer_id, {INPUT_LIST}
FROM v_customer_ml_features
WHERE last_seen_run_id = %(batch_run_id)s
  AND is_scoreable
  AND (last_scored_as_of IS NULL OR %(as_of_date)s::date - last_scored_as_of >= %(cooldown_days)s)
ORDER BY customer_id"""

COUNTS_SQL = """SELECT count(*) FILTER (WHERE NOT is_scoreable) AS onboarding_count,
       count(*) FILTER (WHERE is_scoreable AND last_scored_as_of IS NOT NULL
                        AND %(as_of_date)s::date - last_scored_as_of < %(cooldown_days)s) AS cooldown_skipped
FROM v_customer_ml_features WHERE last_seen_run_id = %(batch_run_id)s"""


def insert_quarantine(conn, batch_run_id: str, quarantined: pd.DataFrame) -> int:
    rows = [
        (
            batch_run_id,
            int(r.row_number),
            r.customer_id,
            Jsonb(to_jsonable(r.raw_record)),
            Jsonb(to_jsonable(r.failed_checks)),
        )
        for r in quarantined.itertuples(index=False)
    ]
    with conn.cursor() as cur:
        cur.executemany(
            "INSERT INTO quarantine_rows (batch_run_id, row_number, customer_id, raw_record, "
            "failed_checks) VALUES (%s, %s, %s, %s, %s)",
            rows,
        )
    return len(rows)


def _param(col: str, value):
    if value is None or (isinstance(value, float) and value != value):
        return None
    if col == "complain":
        return bool(int(value))
    if col in ENUM_CAST:
        return str(value)
    if col in (
        "city_tier",
        "number_of_address",
        "number_of_device_registered",
        "satisfaction_score",
        "order_count",
        "day_since_last_order",
        "coupon_used",
    ):
        return int(value)
    return float(value)


def upsert_customers(conn, batch_run_id: str, as_of: date, valid: pd.DataFrame) -> tuple[int, int]:
    """(new, updated). New rows get first_seen_run_id; every row gets last_seen_run_id and features_as_of."""
    ids = valid["customer_id"].astype(str).tolist()
    existing = {r[0] for r in conn.execute("SELECT customer_id FROM customers WHERE customer_id = ANY(%s)", (ids,))}
    values = ", ".join(f"%s::{ENUM_CAST[c]}" if c in ENUM_CAST else "%s" for c in INPUT_COLUMNS)
    updates = ", ".join(f"{c} = EXCLUDED.{c}" for c in (*INPUT_COLUMNS, "features_as_of", "last_seen_run_id"))
    sql = (
        f"INSERT INTO customers (customer_id, {INPUT_LIST}, features_as_of, first_seen_run_id, last_seen_run_id) "
        f"VALUES (%s, {values}, %s, %s, %s) ON CONFLICT (customer_id) DO UPDATE SET {updates}"
    )
    rows = [
        (str(r["customer_id"]), *(_param(c, r[c]) for c in INPUT_COLUMNS), as_of, batch_run_id, batch_run_id)
        for _, r in valid.iterrows()
    ]
    with conn.cursor() as cur:
        cur.executemany(sql, rows)
    new = sum(1 for i in ids if i not in existing)
    return new, len(ids) - new


def eligible_customers(conn, batch_run_id: str, as_of: date, cooldown_days: int) -> tuple[pd.DataFrame, dict]:
    params = {"batch_run_id": batch_run_id, "as_of_date": as_of, "cooldown_days": cooldown_days}
    cur = conn.execute(ELIGIBILITY_SQL, params)
    frame = pd.DataFrame(cur.fetchall(), columns=[d.name for d in cur.description])
    onboarding, cooldown = conn.execute(COUNTS_SQL, params).fetchone()
    return frame, {"eligible": len(frame), "onboarding_count": int(onboarding), "cooldown_skipped": int(cooldown)}


def insert_predictions(
    conn,
    batch_run_id: str,
    model_version_id: int,
    as_of: date,
    threshold: float,
    medium_floor: float,
    chunk: ScoredChunk,
) -> int:
    rows = [
        (
            batch_run_id,
            cid,
            model_version_id,
            as_of,
            float(p),
            threshold,
            medium_floor,
            Jsonb(to_jsonable(r)),
            Jsonb(to_jsonable(s)),
        )
        for cid, p, r, s in zip(chunk.customer_ids, chunk.probability, chunk.reasons, chunk.snapshots, strict=True)
    ]
    with conn.cursor() as cur:
        cur.executemany(
            "INSERT INTO predictions (batch_run_id, customer_id, model_version_id, as_of_date, "
            "churn_probability, threshold_used, medium_floor_used, shap_top_reasons, features_snapshot) "
            "VALUES (%s, %s, %s, %s, %s, %s, %s, %s, %s)",
            rows,
        )
    return len(rows)


def tier_counts(conn, batch_run_id: str) -> dict[str, int]:
    """Tier counts by SQL (tiers exist only in Postgres)."""
    rows = dict(
        conn.execute(
            "SELECT risk_tier::text, count(*) FROM predictions WHERE batch_run_id = %s GROUP BY 1", (batch_run_id,)
        ).fetchall()
    )
    return {t: int(rows.get(t, 0)) for t in ("HIGH", "MEDIUM", "LOW")}


def close_counts(conn, batch_run_id: str, counts: Mapping[str, int], model_version_id: int) -> None:
    conn.execute(
        "UPDATE batch_runs SET rows_received = %(rows_received)s, rows_quarantined = %(rows_quarantined)s, "
        "rows_loaded = %(rows_loaded)s, customers_eligible = %(customers_eligible)s, "
        "customers_scored = %(customers_scored)s, onboarding_count = %(onboarding_count)s, "
        "cooldown_skipped = %(cooldown_skipped)s, model_version_id = %(mv)s, "
        "high_count = (SELECT count(*) FROM predictions WHERE batch_run_id = %(id)s AND risk_tier = 'HIGH'), "
        "medium_count = (SELECT count(*) FROM predictions WHERE batch_run_id = %(id)s AND risk_tier = 'MEDIUM'), "
        "low_count = (SELECT count(*) FROM predictions WHERE batch_run_id = %(id)s AND risk_tier = 'LOW') "
        "WHERE batch_run_id = %(id)s",
        {**counts, "mv": model_version_id, "id": batch_run_id},
    )


def export_predictions(conn, batch_run_id: str) -> pd.DataFrame:
    cur = conn.execute(
        "SELECT customer_id, churn_probability AS probability, churn_label AS label, "
        "risk_tier::text AS tier, shap_top_reasons, features_snapshot->'imputed' AS imputed_fields "
        "FROM predictions WHERE batch_run_id = %s ORDER BY churn_probability DESC, customer_id",
        (batch_run_id,),
    )
    frame = pd.DataFrame(cur.fetchall(), columns=[d.name for d in cur.description])
    for i in range(3):
        frame[f"reason_{i + 1}"] = [r[i]["label"] if len(r) > i else "" for r in frame["shap_top_reasons"]]
    return frame.drop(columns=["shap_top_reasons"])


def export_quarantine(conn, batch_run_id: str) -> pd.DataFrame:
    cur = conn.execute(
        "SELECT row_number, customer_id, failed_checks FROM quarantine_rows WHERE batch_run_id = %s "
        "ORDER BY row_number",
        (batch_run_id,),
    )
    return pd.DataFrame(cur.fetchall(), columns=[d.name for d in cur.description])
