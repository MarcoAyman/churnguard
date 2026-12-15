"""stage6-batch_scoring (STAGE_PIPELINE_PLAN.md 5.6): land, validate, quarantine, load, select_model,
eligibility, score, write. One data transaction from quarantine to write; the file moves only after commit."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
import psycopg

from churnguard.core.contract.customers_schema import REQUIRED_RAW, to_canonical, unseen_levels, validate_customers
from churnguard.core.hashing import sha256_file
from churnguard.core.landing import move_processed, move_rejected, parse_name
from churnguard.core.manifest import db_entry, to_jsonable
from churnguard.core.registry import production_row, staging_versions
from churnguard.core.runner import StageContext, StageFailed
from churnguard.stages.stage6_batch_scoring import store
from churnguard.stages.stage6_batch_scoring.model_loader import ModelHashMismatch, load_production
from churnguard.stages.stage6_batch_scoring.scorer import live_frame, score_in_chunks

STAGE = "stage6-batch_scoring"
NEXT_STAGE = "stage7-monitoring"


def _write_json(ctx: StageContext, name: str, data: dict) -> None:
    ctx.out(name).write_text(json.dumps(to_jsonable(data), indent=2) + "\n", encoding="utf-8")


def _land(ctx: StageContext, mapping: dict) -> tuple[Path, object, str, pd.DataFrame]:
    """Check the landed file, hash it, read it, and record file, sha256 and as_of on this run's row."""
    with ctx.step("land") as s:
        if not ctx.options.source_file:
            raise StageFailed("a scoring run needs a landed customers file")
        path = Path(ctx.options.source_file)
        if not path.is_file():
            raise StageFailed(f"landed file {ctx.paths.rel(path)} not found")
        prefix, as_of = parse_name(path)
        if prefix != "customers":
            raise StageFailed(f"{path.name} is not a customers file; stage 6 scores customers_<as_of>.csv only")
        sha = sha256_file(path)
        try:
            raw = pd.read_csv(path, dtype={mapping["id"]: str})
        except (pd.errors.EmptyDataError, pd.errors.ParserError, UnicodeDecodeError) as exc:
            raise StageFailed(f"{path.name} is unreadable: {exc}") from None
        if raw.empty:
            raise StageFailed(f"{path.name} is empty")
        try:
            with ctx.connect(autocommit=True) as conn:
                conn.execute(
                    "UPDATE batch_runs SET source_file = %s, source_sha256 = %s, as_of_date = %s "
                    "WHERE batch_run_id = %s",
                    (ctx.paths.rel(path), sha, as_of, ctx.run.batch_run_id),
                )
        except psycopg.errors.UniqueViolation:
            raise StageFailed(f"{path.name} (sha256 {sha[:8]}) was already processed by a completed run") from None
        _write_json(
            ctx,
            "landing_receipt.json",
            {
                "file": ctx.paths.rel(path),
                "bytes": path.stat().st_size,
                "sha256": sha,
                "rows": len(raw),
                "as_of_date": as_of.isoformat(),
            },
        )
        ctx.record_input(
            {"kind": "file", "path": ctx.paths.rel(path), "sha256": sha, "rows": len(raw), "columns": raw.shape[1]}
        )
        s.detail = f"{path.name}   {len(raw)} rows   sha256 {sha[:4]}..."
    return path, as_of, sha, raw


def _validate(ctx: StageContext, path: Path, raw: pd.DataFrame, mapping: dict):
    """Rename and alias, then the Pandera contract. A missing column rejects the file (A2) and fails the run."""
    with ctx.step("validate") as s:
        aliases = ctx.model_config.section("stage1-data_cleaning")["aliases"]
        frame, missing, extra = to_canonical(raw, mapping, aliases)
        if missing:
            listed = ", ".join(missing)
            rejected = move_rejected(path, ctx.paths.rejected_dir, f"missing column {listed}")
            ctx.events.step(
                STAGE,
                "validate",
                "critical",
                f"A2 critical: file rejected, missing column {listed}",
                {"rule": "A2", "missing": missing, "extra": extra},
            )
            ctx.add_output_external(rejected, role="moved")
            raise StageFailed(
                f"missing column {listed}: file moved to landing/rejected/", error_type="ContractRejected"
            )
        result = validate_customers(frame)
        unseen = unseen_levels(frame)
        _write_json(
            ctx,
            "contract_report.json",
            {
                "expected_columns": REQUIRED_RAW(mapping),
                "found_columns": list(raw.columns),
                "extra_columns": extra,
                "rows_received": len(frame),
                "rows_valid": len(result.valid),
                "rows_quarantined": len(result.quarantined),
                "failures_per_check": result.failures_per_check,
                "unseen_levels": unseen,
            },
        )
        present = len(REQUIRED_RAW(mapping)) - len(missing)
        s.detail = f"{present} columns present, {len(extra)} extra; {len(result.quarantined)} rows fail the contract"
        if unseen:
            text = "; ".join(
                f"{col}: {', '.join(f'{k} x{v}' for k, v in levels.items())}" for col, levels in unseen.items()
            )
            s.warn()
            ctx.warn(f"unseen categories: {text}")
    return result, unseen


def run(ctx: StageContext) -> None:
    ctx.folder.mkdir(parents=True, exist_ok=True)
    section = ctx.section
    if ctx.model_config is None:
        raise StageFailed("stage6-batch_scoring needs config/model.yaml (the raw column mapping)")
    mapping = ctx.model_config.mapping
    batch_run_id = ctx.run.batch_run_id
    path, as_of, _sha, raw = _land(ctx, mapping)
    result, _unseen = _validate(ctx, path, raw, mapping)
    received, quarantined, loaded = len(raw), len(result.quarantined), len(result.valid)
    conn = None
    try:
        with ctx.step("quarantine") as s:
            conn = ctx.connect()
            store.insert_quarantine(conn, batch_run_id, result.quarantined)
            rate = quarantined / received
            per_check = ", ".join(
                f"{key.replace(':', ' ')} {n}" for key, n in sorted(result.failures_per_check.items())
            )
            s.detail = f"{quarantined} rows quarantined" + (f": {per_check}" if per_check else "")
            s.payload = {"failures_per_check": result.failures_per_check, "quarantine_rate": rate}
            band = ctx.config.section("stage7-monitoring")["quarantine_rate"]
            if rate >= band["warning"]:
                s.warn()
                ctx.warn(f"quarantine rate {rate:.1%} is at or above the {band['warning']:.0%} warning band")

        with ctx.step("load") as s:
            new, updated = store.upsert_customers(conn, batch_run_id, as_of, result.valid)
            onboarding, scoreable = conn.execute(
                "SELECT count(*) FILTER (WHERE NOT is_scoreable), count(*) FILTER (WHERE is_scoreable) "
                "FROM customers WHERE last_seen_run_id = %s",
                (batch_run_id,),
            ).fetchone()
            _write_json(
                ctx,
                "load_summary.json",
                {"new": new, "updated": updated, "scoreable": int(scoreable), "onboarding": int(onboarding)},
            )
            s.detail = f"{new + updated} customers upserted ({new} new, {updated} updated); {onboarding} onboarding"

        with ctx.step("select_model") as s:
            row = production_row(conn)
            if row is None:
                raise StageFailed(
                    "no production model: run make promote VERSION=v2.0.0, then land the file again "
                    "(the watcher and Run project move a failed run's file to landing/rejected/)"
                )
            try:
                model = load_production(row, ctx.paths.base)
            except ModelHashMismatch as exc:
                raise StageFailed(str(exc), error_type="ModelHashMismatch") from None
            artifact_dir = str(row["artifact_dir"]).rstrip("/")  # stored as models/registry/vX.Y.Z/
            staging = [v for v in staging_versions(conn) if v != model.version]
            _write_json(
                ctx,
                "model_used.json",
                {
                    "version": model.version,
                    "model_version_id": model.model_version_id,
                    "hashes": model.hashes,
                    "threshold": model.threshold,
                    "medium_floor": model.medium_floor,
                    "method": model.method,
                    "promoted_at": row["promoted_at"],
                    "artifact_dir": artifact_dir,
                },
            )
            ctx.record_input(db_entry("model_versions", where="stage = production", rows=1))
            for name, digest in model.hashes.items():
                ctx.record_input({"kind": "file", "path": f"{artifact_dir}/{name}", "sha256": digest, "verified": True})
            ctx.manifest.model_version = model.version
            s.detail = f"production {model.version}, {len(model.hashes)} file hashes verified" + "".join(
                f"; {v} is staging, not promoted" for v in staging
            )

        with ctx.step("eligibility") as s:
            frame, counts = store.eligible_customers(conn, batch_run_id, as_of, section["cooldown_days"])
            _write_json(
                ctx,
                "eligibility.json",
                {
                    "sql": store.ELIGIBILITY_SQL,
                    "params": {
                        "batch_run_id": batch_run_id,
                        "as_of_date": as_of.isoformat(),
                        "cooldown_days": section["cooldown_days"],
                    },
                    **counts,
                },
            )
            s.detail = (
                f"{counts['eligible']} eligible; {counts['onboarding_count']} onboarding; "
                f"{counts['cooldown_skipped']} cooldown"
            )
            if counts["eligible"] == 0:
                s.warn()
                ctx.warn("0 eligible customers")

        with ctx.step("score") as s:
            probabilities: list[np.ndarray] = []
            chunks = []
            if len(frame):
                for chunk in score_in_chunks(
                    model.bundle,
                    model.booster,
                    live_frame(frame),
                    chunk_size=section["chunk_size"],
                    k=section["top_reasons"],
                ):
                    store.insert_predictions(
                        conn, batch_run_id, model.model_version_id, as_of, model.threshold, model.medium_floor, chunk
                    )
                    probabilities.append(chunk.probability)
                    chunks.append({"rows": len(chunk.customer_ids), "duration_ms": chunk.duration_ms})
            scored = sum(c["rows"] for c in chunks)
            s.payload = {"chunks": chunks}
            word = "chunk" if len(chunks) == 1 else "chunks"
            s.detail = f"{scored} scored in {len(chunks)} {word}, top-{section['top_reasons']} SHAP reasons each"

        with ctx.step("write") as s:
            tiers = store.tier_counts(conn, batch_run_id)
            store.close_counts(
                conn,
                batch_run_id,
                {
                    "rows_received": received,
                    "rows_quarantined": quarantined,
                    "rows_loaded": loaded,
                    "customers_eligible": counts["eligible"],
                    "customers_scored": scored,
                    "onboarding_count": counts["onboarding_count"],
                    "cooldown_skipped": counts["cooldown_skipped"],
                },
                model.model_version_id,
            )
            conn.commit()
            moved = move_processed(path, ctx.paths.processed_dir(ctx.run.run_id))
            predictions = store.export_predictions(conn, batch_run_id)
            predictions.to_csv(ctx.out("predictions.csv"), index=False)
            quarantine = store.export_quarantine(conn, batch_run_id)
            quarantine.to_csv(ctx.out("quarantine_rows.csv"), index=False)
            mean_probability = float(np.concatenate(probabilities).mean()) if probabilities else None
            flagged_share = tiers["HIGH"] / scored if scored else None
            _write_json(
                ctx,
                "score_summary.json",
                {
                    "scored": scored,
                    "tiers": tiers,
                    "mean_probability": mean_probability,
                    "flagged_share": flagged_share,
                },
            )
            for name in (
                "landing_receipt.json",
                "contract_report.json",
                "load_summary.json",
                "eligibility.json",
                "model_used.json",
            ):
                ctx.add_output_file(name, role="report")
            ctx.add_output_file("quarantine_rows.csv", role="export", rows=len(quarantine), columns=quarantine.shape[1])
            ctx.add_output_file(
                "predictions.csv", role="export", rows=len(predictions), columns=predictions.shape[1], primary=True
            )
            ctx.add_output_file("score_summary.json", role="report")
            ctx.add_output_db("predictions", role="truth", rows_written=scored)
            ctx.add_output_db("quarantine_rows", role="truth", rows_written=quarantined)
            ctx.add_output_db("customers", role="truth", rows_written=new + updated)
            ctx.add_output_external(moved, role="moved")
            s.detail = (
                f"predictions +{scored}, quarantine_rows +{quarantined}; "
                f"file moved to landing/processed/{ctx.run.run_id}/"
            )
    finally:
        if conn is not None:
            conn.rollback()  # no-op after the commit in `write`
            conn.close()

    ctx.metrics(
        rows_received=received,
        rows_quarantined=quarantined,
        rows_loaded=loaded,
        quarantine_rate=quarantined / received,
        customers_new=new,
        customers_updated=updated,
        eligible=counts["eligible"],
        onboarding=counts["onboarding_count"],
        cooldown_skipped=counts["cooldown_skipped"],
        scored=scored,
        high=tiers["HIGH"],
        medium=tiers["MEDIUM"],
        low=tiers["LOW"],
        mean_probability=mean_probability,
        flagged_share=flagged_share,
    )
    ctx.decision(
        "tiers",
        "computed by tier_of() in SQL",
        "RESTRUCTURE_PLAN.md 5.1",
        f"threshold {model.threshold}, medium floor {model.medium_floor}",
    )
    ctx.set_next(
        NEXT_STAGE,
        [
            "predictions (this run)",
            f"{STAGE}/contract_report.json",
            f"{STAGE}/model_used.json",
            f"{artifact_dir}/reference_profile.json",
        ],
    )
