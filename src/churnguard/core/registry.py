"""Deployment truth in model_versions (STAGE_PIPELINE_PLAN.md 2.4): which model is in production, and
promotion through the SQL function promote_model() (one transaction, two registry events)."""

from __future__ import annotations

import psycopg

from churnguard.core.config import Settings

PRODUCTION_SQL = (
    "SELECT model_version_id, version, artifact_dir, model_sha256, bundle_sha256, reference_profile_sha256, "
    "decision_threshold, medium_floor, threshold_method, metrics, cost_fn_eur, cost_fp_eur, promoted_at "
    "FROM model_versions WHERE stage = 'production'"
)


class PromotionError(RuntimeError):
    pass


def production_row(conn) -> dict | None:
    cur = conn.execute(PRODUCTION_SQL)
    row = cur.fetchone()
    if row is None:
        return None
    out = dict(zip([d.name for d in cur.description], row, strict=True))
    out["cost_fn_eur"], out["cost_fp_eur"] = float(out["cost_fn_eur"]), float(out["cost_fp_eur"])
    return out


def staging_versions(conn) -> list[str]:
    return [
        r[0] for r in conn.execute("SELECT version FROM model_versions WHERE stage = 'staging' ORDER BY registered_at")
    ]


def promote(conn, version: str, actor: str, reason: str, *, commit: bool = True) -> int:
    try:
        model_version_id = conn.execute("SELECT promote_model(%s, %s, %s)", (version, actor, reason)).fetchone()[0]
    except psycopg.errors.RaiseException as exc:
        conn.rollback()
        raise PromotionError(str(exc).splitlines()[0].removeprefix("promote_model: ")) from None
    if commit:
        conn.commit()
    return model_version_id


def promote_if_none(settings: Settings, database: str, model_version_id: int, *, actor: str) -> str:
    """Promote this model only when nothing is in production (make project). Returns the line to print."""
    from churnguard.core.db import connect

    with connect(settings, "app", settings.database(database)) as conn:
        current = production_row(conn)
        version = conn.execute(
            "SELECT version FROM model_versions WHERE model_version_id = %s", (model_version_id,)
        ).fetchone()[0]
        if current is not None:
            return f"production stays {current['version']} (make project promotes only when none is in production)"
        promote(conn, version, actor, "first production model for make project")
        return f"promoted {version} to production (no model was in production)"
