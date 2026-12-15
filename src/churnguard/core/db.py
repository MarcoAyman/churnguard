"""Postgres access: connections, databases, append-only migrations and the run store.

`schema_migrations` (file name + sha256) is bookkeeping, like MLflow's tables in schema `mlflow`; it is not
one of the ten project tables. Migrations run as the bootstrap superuser from .env; the app and read roles
get their passwords afterwards, so no password is ever written into a migration file.
"""

from __future__ import annotations

from datetime import datetime
from pathlib import Path

import psycopg
from psycopg import sql
from psycopg.conninfo import make_conninfo

from churnguard.core.config import ROLE_APP, ROLE_READ, Settings, SettingsError
from churnguard.core.hashing import sha256_file

ADVISORY_LOCK_KEY = 7_412_026  # one session lock shared by every ChurnGuard run (RESTRUCTURE_PLAN.md 5.8)
PROJECT_TABLES = (
    "pipeline_events",
    "monitor_results",
    "customer_outcomes",
    "predictions",
    "quarantine_rows",
    "customers",
    "training_rows",
    "feature_stats",
    "model_versions",
    "batch_runs",
)
SCHEMA_MIGRATIONS_DDL = (
    "CREATE TABLE IF NOT EXISTS schema_migrations (filename text PRIMARY KEY, sha256 char(64) NOT NULL, "
    "applied_at timestamptz NOT NULL DEFAULT now())"
)


class DatabaseUnavailable(RuntimeError):
    pass


class MigrationChanged(RuntimeError):
    pass


class RunLocked(RuntimeError):
    pass


def conninfo(settings: Settings, role: str = "app", dbname: str | None = None) -> str:
    users = {
        "admin": (settings.admin_user, settings.admin_password),
        "app": (settings.app_user, settings.app_password),
        "read": (settings.read_user, settings.read_password),
    }
    if role not in users:
        raise ValueError(f"unknown role {role!r}; one of admin, app, read")
    user, password = users[role]
    if not password:
        raise SettingsError(f"no {role} password in this process: its settings hold the read role only")
    return make_conninfo(
        host=settings.pg_host,
        port=settings.pg_port,
        dbname=dbname or settings.pg_db,
        user=user,
        password=password,
        connect_timeout=5,
        application_name="churnguard",
    )


def connect(
    settings: Settings, role: str = "app", dbname: str | None = None, autocommit: bool = False
) -> psycopg.Connection:
    try:
        return psycopg.connect(conninfo(settings, role, dbname), autocommit=autocommit)
    except psycopg.OperationalError as exc:
        text = str(exc).strip()
        first = text.splitlines()[0] if text else type(exc).__name__
        for secret in settings.secrets():
            first = first.replace(secret, "***")
        raise DatabaseUnavailable(
            f"cannot connect to Postgres {settings.pg_host}:{settings.pg_port}/{dbname or settings.pg_db} "
            f"as {role}: {first}. Is it up? Run `make up`."
        ) from None


def is_reachable(settings: Settings) -> bool:
    try:
        with connect(settings, "admin", autocommit=True) as conn:
            conn.execute("SELECT 1")
        return True
    except DatabaseUnavailable:
        return False


def ensure_database(settings: Settings, dbname: str) -> bool:
    """Create the database when missing; True when it was created."""
    with connect(settings, "admin", "postgres", autocommit=True) as conn:
        if conn.execute("SELECT 1 FROM pg_database WHERE datname = %s", (dbname,)).fetchone():
            return False
        conn.execute(sql.SQL("CREATE DATABASE {}").format(sql.Identifier(dbname)))
        return True


def apply_migrations(settings: Settings, dbname: str, migrations_dir: Path) -> list[str]:
    """Apply new *.sql files in name order, each in its own transaction; refuse a changed applied file."""
    applied: list[str] = []
    with connect(settings, "admin", dbname, autocommit=True) as conn:
        conn.execute(SCHEMA_MIGRATIONS_DDL)
        done = dict(conn.execute("SELECT filename, sha256 FROM schema_migrations").fetchall())
        for path in sorted(Path(migrations_dir).glob("*.sql")):
            digest = sha256_file(path)
            if path.name in done:
                if done[path.name] != digest:
                    raise MigrationChanged(
                        f"{path.name} changed after it was applied (sha256 {done[path.name][:8]} -> {digest[:8]}); "
                        "migrations are append-only: put the change in a new file"
                    )
                continue
            with conn.transaction():
                conn.execute(path.read_text(encoding="utf-8"))
                conn.execute("INSERT INTO schema_migrations (filename, sha256) VALUES (%s, %s)", (path.name, digest))
            applied.append(path.name)
        roles = conn.execute("SELECT count(*) FROM pg_roles WHERE rolname IN (%s, %s)", (ROLE_APP, ROLE_READ))
        if roles.fetchone()[0] == 2:
            for role, password in ((ROLE_APP, settings.app_password), (ROLE_READ, settings.read_password)):
                conn.execute(
                    sql.SQL("ALTER ROLE {} WITH LOGIN PASSWORD {}").format(sql.Identifier(role), sql.Literal(password))
                )
    return applied


def truncate_all(conn: psycopg.Connection) -> None:
    """Empty every project table (test database only; needs the admin role)."""
    conn.execute(
        sql.SQL("TRUNCATE {} RESTART IDENTITY CASCADE").format(
            sql.SQL(", ").join(sql.Identifier(t) for t in PROJECT_TABLES)
        )
    )


def reset_training_data(settings: Settings, dbname: str) -> dict[str, int]:
    """`make reset-training-data`: truncate training_rows and feature_stats (development only)."""
    with connect(settings, "admin", dbname, autocommit=True) as conn:
        counts = {
            t: conn.execute(sql.SQL("SELECT count(*) FROM {}").format(sql.Identifier(t))).fetchone()[0]
            for t in ("training_rows", "feature_stats")
        }
        conn.execute("TRUNCATE training_rows, feature_stats")
    return counts


class PgRunStore:
    """batch_runs rows and the run lock, on one autocommit connection (rows survive a failed stage)."""

    def __init__(self, conn: psycopg.Connection) -> None:
        if not conn.autocommit:
            raise ValueError("PgRunStore needs an autocommit connection")
        self.conn = conn

    def acquire_lock(self) -> None:
        got = self.conn.execute("SELECT pg_try_advisory_lock(%s)", (ADVISORY_LOCK_KEY,)).fetchone()[0]
        if not got:
            raise RunLocked("another ChurnGuard run holds the run lock; wait for it to finish")

    def release_lock(self) -> None:
        self.conn.execute("SELECT pg_advisory_unlock(%s)", (ADVISORY_LOCK_KEY,))

    def reap_stale(self) -> list[str]:
        """With the lock held, any `running` row belongs to a dead process: mark it failed (step `reap`)."""
        rows = self.conn.execute(
            "UPDATE batch_runs SET status = 'failed', failed_step = 'reap', completed_at = now(), "
            "error_message = 'stale run: its process ended before closing it (reaped by the next run)' "
            "WHERE status = 'running' RETURNING batch_run_id"
        ).fetchall()
        return [str(r[0]) for r in rows]

    def open_run(
        self, run_type: str, triggered_by: str, config_sha256: str | None, code_version: str | None
    ) -> tuple[str, datetime]:
        row = self.conn.execute(
            "INSERT INTO batch_runs (run_type, triggered_by, config_sha256, code_version) "
            "VALUES (%s::run_type, %s::run_trigger, %s, %s) RETURNING batch_run_id, started_at",
            (run_type, triggered_by, config_sha256, code_version),
        ).fetchone()
        return str(row[0]), row[1]

    def set_run_dir(self, batch_run_id: str, run_dir: str) -> None:
        self.conn.execute("UPDATE batch_runs SET run_dir = %s WHERE batch_run_id = %s", (run_dir, batch_run_id))

    def close_completed(self, batch_run_id: str, model_version_id: int | None = None) -> None:
        self.conn.execute(
            "UPDATE batch_runs SET status = 'completed', completed_at = now(), "
            "model_version_id = COALESCE(%s, model_version_id) WHERE batch_run_id = %s",
            (model_version_id, batch_run_id),
        )

    def close_failed(self, batch_run_id: str, failed_stage: str | None, failed_step: str | None, message: str) -> None:
        self.conn.execute(
            "UPDATE batch_runs SET status = 'failed', completed_at = now(), failed_stage = %s, failed_step = %s, "
            "error_message = %s WHERE batch_run_id = %s",
            (failed_stage, failed_step, message[:2000], batch_run_id),
        )
