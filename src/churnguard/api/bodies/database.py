"""Database screen: the 10 tables and 6 views (fixed allow-list, so composed SQL can never name another object),
their columns (enums by name, with their labels), keys, insert-only triggers, writers (stage contract plus the
runner) and view sources, read through pg_catalog (information_schema hides constraints and view usage of objects
the read role does not own)."""

from __future__ import annotations

import uuid

from psycopg import sql

from churnguard.api.reader import Reader
from churnguard.core.db import PROJECT_TABLES
from churnguard.core.stages import STAGES

VIEWS = (
    "v_customer_ml_features",
    "v_customer_latest_risk",
    "v_top_at_risk",
    "v_churn_trend",
    "v_cohort_performance",
    "v_prediction_lineage",
)
OBJECTS = (*sorted(PROJECT_TABLES), *VIEWS)
# Writers the stage contracts' db_writes do not list (code facts, checked by the tests): the runner opens a batch_runs
# row for every run of any kind (core.runner._execute -> core.db.PgRunStore.open_run; stages 6, 7 and 8 then update
# it) and logs every stage's start, steps and end to pipeline_events (core.events.PgEventSink; stage 5 adds
# registry events).
RUNNER_WRITES = {"batch_runs": "opens_every_run", "pipeline_events": "logs_every_stage"}
ROW_LIMIT = 1000
ROW_LIMIT_MAX = 10000

COLUMNS_SQL = (
    "SELECT table_name::text AS table_name, column_name::text AS column_name, data_type::text AS data_type, "
    "udt_name::text AS udt_name, is_nullable = 'YES' AS nullable FROM information_schema.columns "
    "WHERE table_schema = 'public' "
    "AND table_name = ANY(%s) ORDER BY table_name, ordinal_position"
)
KEYS_SQL = """SELECT c.conrelid::regclass::text AS table_name, c.contype::text AS kind, c.conname::text AS name,
       a.attname::text AS column_name, c.confrelid::regclass::text AS ref_table, af.attname::text AS ref_column
FROM pg_constraint c
CROSS JOIN LATERAL unnest(c.conkey, COALESCE(c.confkey, c.conkey)) WITH ORDINALITY AS k(col, refcol, ord)
JOIN pg_attribute a ON a.attrelid = c.conrelid AND a.attnum = k.col
LEFT JOIN pg_attribute af ON af.attrelid = c.confrelid AND af.attnum = k.refcol
WHERE c.connamespace = 'public'::regnamespace AND c.contype IN ('p', 'f')
ORDER BY 1, 2, 3, k.ord"""
ENUMS_SQL = (
    "SELECT t.typname::text AS name, array_agg(e.enumlabel::text ORDER BY e.enumsortorder) AS labels "
    "FROM pg_type t JOIN pg_enum e ON e.enumtypid = t.oid WHERE t.typnamespace = 'public'::regnamespace "
    "GROUP BY t.typname"
)
INSERT_ONLY_SQL = (
    "SELECT DISTINCT t.tgrelid::regclass::text AS table_name FROM pg_trigger t JOIN pg_proc p ON p.oid = t.tgfoid "
    "WHERE p.proname = 'refuse_change' AND NOT t.tgisinternal ORDER BY 1"
)
VIEW_READS_SQL = """SELECT DISTINCT v.relname::text AS view_name, t.relname::text AS reads
FROM pg_depend d
JOIN pg_rewrite r ON r.oid = d.objid
JOIN pg_class v ON v.oid = r.ev_class
JOIN pg_class t ON t.oid = d.refobjid
WHERE d.classid = 'pg_rewrite'::regclass AND d.refclassid = 'pg_class'::regclass AND v.relkind = 'v'
  AND v.relnamespace = 'public'::regnamespace AND t.relname <> v.relname
ORDER BY 1, 2"""


class UnknownObject(LookupError):
    pass


class BadRows(ValueError):
    pass


def _count(reader: Reader, name: str) -> int:
    return reader.scalar(sql.SQL("SELECT count(*) FROM {}").format(sql.Identifier(name)))


def schema_body(reader: Reader) -> dict:
    columns: dict[str, list[dict]] = {name: [] for name in OBJECTS}
    enums = {r["name"]: list(r["labels"]) for r in reader.rows(ENUMS_SQL)}
    for row in reader.rows(COLUMNS_SQL, (list(OBJECTS),)):
        # information_schema says USER-DEFINED for an enum: name the type instead, with its labels in order
        user_type = row["data_type"] == "USER-DEFINED"
        columns[row["table_name"]].append(
            {
                "name": row["column_name"],
                "type": row["udt_name"] if user_type else row["data_type"],
                "enum": enums.get(row["udt_name"]) if user_type else None,
                "nullable": row["nullable"],
                "pk": False,
                "fk": None,
            }
        )
    pks: dict[str, list[str]] = {}
    fks: dict[str, list[dict]] = {}
    for key in reader.rows(KEYS_SQL):
        if key["table_name"] not in columns:
            continue
        if key["kind"] == "p":
            pks.setdefault(key["table_name"], []).append(key["column_name"])
        else:
            fks.setdefault(key["table_name"], []).append(
                {"column": key["column_name"], "table": key["ref_table"], "ref_column": key["ref_column"]}
            )
    insert_only = {r["table_name"] for r in reader.rows(INSERT_ONLY_SQL)}
    reads: dict[str, list[str]] = {}
    for row in reader.rows(VIEW_READS_SQL):
        reads.setdefault(row["view_name"], []).append(row["reads"])
    writers = {t: [s.name for s in STAGES if t in s.db_writes] for t in PROJECT_TABLES}
    for name, cols in columns.items():
        for col in cols:
            col["pk"] = col["name"] in pks.get(name, [])
            col["fk"] = next(
                (
                    {"table": f["table"], "column": f["ref_column"]}
                    for f in fks.get(name, [])
                    if f["column"] == col["name"]
                ),
                None,
            )
    tables = [
        {
            "name": name,
            "columns": columns[name],
            "primary_key": pks.get(name, []),
            "foreign_keys": fks.get(name, []),
            "rows": _count(reader, name),
            "insert_only": name in insert_only,
            "writers": writers[name],
            "runner_writes": RUNNER_WRITES.get(name),
            "has_run_filter": any(c["name"] == "batch_run_id" for c in columns[name]),
        }
        for name in sorted(PROJECT_TABLES)
    ]
    views = [
        {"name": name, "columns": columns[name], "reads": reads.get(name, []), "rows": _count(reader, name)}
        for name in VIEWS
    ]
    return {"tables": tables, "views": views}


def rows_body(reader: Reader, name: str, limit: int, run: str | None) -> dict:
    if name not in OBJECTS:
        raise UnknownObject(name)
    if not 1 <= limit <= ROW_LIMIT_MAX:
        raise BadRows(f"limit must be 1 to {ROW_LIMIT_MAX:,}")
    names = [
        r["column_name"]
        for r in reader.rows(
            "SELECT column_name::text AS column_name FROM information_schema.columns WHERE table_schema = 'public' "
            "AND table_name = %s ORDER BY ordinal_position",
            (name,),
        )
    ]
    if run is not None:
        if "batch_run_id" not in names:
            raise BadRows(f"{name} has no batch_run_id")
        try:
            run = str(uuid.UUID(run))
        except ValueError:
            raise BadRows("run must be a batch_run_id (a uuid)") from None
    where = sql.SQL(" WHERE batch_run_id = %s") if run else sql.SQL("")
    params = (run,) if run else ()
    table = sql.Identifier(name)
    total = reader.scalar(sql.SQL("SELECT count(*) FROM {}{}").format(table, where), params or None)
    # A stable page: primary-key order for tables, every column for views (ORDER BY 1 ties on composite keys).
    keys = [k["column_name"] for k in reader.rows(KEYS_SQL) if k["table_name"] == name and k["kind"] == "p"]
    order = sql.SQL(", ").join(sql.Identifier(c) for c in (keys or names))
    found = reader.rows(
        sql.SQL("SELECT * FROM {}{} ORDER BY {} LIMIT %s").format(table, where, order), (*params, limit)
    )
    return {
        "object": name,
        "total": total,
        "limit": limit,
        "run": run,
        "columns": names,
        "rows": [[r[c] for c in names] for r in found],
    }


def lineage_body(reader: Reader, prediction_id: int) -> dict | None:
    return reader.one("SELECT * FROM v_prediction_lineage WHERE prediction_id = %s", (prediction_id,))
