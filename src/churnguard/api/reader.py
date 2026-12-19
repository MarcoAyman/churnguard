"""One read-role database connection per request; rows come back as JSON-safe dicts. The console never writes to
the database: every SQL statement here is a SELECT."""

from __future__ import annotations

import uuid
from collections.abc import Iterator
from contextlib import contextmanager
from decimal import Decimal

import pandas as pd

from churnguard.core.config import Settings
from churnguard.core.manifest import to_jsonable
from churnguard.core.paths import Paths


def jsonable(value: object) -> object:
    """core.manifest.to_jsonable plus what psycopg and pandas hand back: Decimal to float, UUID to text, pandas
    NA/NaT to None; tuples become lists."""
    if isinstance(value, dict):
        return {str(k): jsonable(v) for k, v in value.items()}
    if isinstance(value, list | tuple):
        return [jsonable(v) for v in value]
    if isinstance(value, Decimal):
        return float(value)
    if isinstance(value, uuid.UUID):
        return str(value)
    if value is pd.NA or value is pd.NaT:
        return None
    return to_jsonable(value)


class Reader:
    """A read-role connection and the work folder (runs/, models/registry/, landing/)."""

    def __init__(self, conn, paths: Paths) -> None:
        self.conn = conn
        self.paths = paths

    def rows(self, query, params: tuple | None = None) -> list[dict]:
        cur = self.conn.execute(query, params)
        names = [d.name for d in cur.description]
        return [jsonable(dict(zip(names, row, strict=True))) for row in cur.fetchall()]

    def one(self, query, params: tuple | None = None) -> dict | None:
        found = self.rows(query, params)
        return found[0] if found else None

    def scalar(self, query, params: tuple | None = None):
        row = self.conn.execute(query, params).fetchone()
        return None if row is None else jsonable(row[0])

    @classmethod
    @contextmanager
    def open(cls, settings: Settings, database: str, paths: Paths) -> Iterator[Reader]:
        from churnguard.core.db import connect

        with connect(settings, "read", settings.database(database), autocommit=True) as conn:
            yield cls(conn, paths)
