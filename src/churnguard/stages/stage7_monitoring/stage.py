"""stage7-monitoring. Scoring runs: drift_data, drift_schema, drift_prediction,
alert. Labels runs: land_outcomes, validate_outcomes, labels, performance, alert."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
import psycopg

from churnguard.core.contract.customers import INPUT_COLUMNS, NULLABLE
from churnguard.core.contract.customers_schema import GATE_COLUMNS
from churnguard.core.contract.outcomes import OUTCOME_COLUMNS, QUARANTINE_COLUMNS, validate_outcomes
from churnguard.core.hashing import sha256_file
from churnguard.core.landing import move_processed, move_rejected, parse_name
from churnguard.core.manifest import db_entry, to_jsonable
from churnguard.core.runner import StageContext, StageFailed
from churnguard.stages.stage6_batch_scoring.scorer import live_frame
from churnguard.stages.stage6_batch_scoring.store import insert_quarantine
from churnguard.stages.stage7_monitoring import store
from churnguard.stages.stage7_monitoring.alerts import Alert, drift_alerts, performance_alerts
from churnguard.stages.stage7_monitoring.bands import worst
from churnguard.stages.stage7_monitoring.drift import data_drift
from churnguard.stages.stage7_monitoring.labels import build_windows
from churnguard.stages.stage7_monitoring.performance import cohort_metrics, cohorts_for, grade
from churnguard.stages.stage7_monitoring.prediction_drift import prediction_drift
from churnguard.stages.stage7_monitoring.schema_drift import schema_drift

STAGE = "stage7-monitoring"
STAGE6 = "stage6-batch_scoring"
NEXT_STAGE = "stage8-reporting"
# nullable inputs the live contract still lets through (the gate fields are required at scoring time)
LIVE_NULLABLE = [c for c in INPUT_COLUMNS if c in NULLABLE and c not in GATE_COLUMNS]
PERF_METRICS = ("recall", "precision", "auc_roc", "brier", "business_cost_eur", "n_labelled", "n_churned")
COHORT_COLUMNS = [
    "cohort_batch_run_id",
    "cohort",
    "n_labelled",
    "n_churned",
    "tp",
    "fp",
    "fn",
    "tn",
    "recall",
    "precision",
    "auc_roc",
    "brier",
    "business_cost_eur",
    "recall_status",
    "precision_status",
]


def _write_json(ctx: StageContext, name: str, data: object) -> None:
    ctx.out(name).write_text(json.dumps(to_jsonable(data), indent=2) + "\n", encoding="utf-8")


def _frame(conn, sql: str, params: tuple) -> pd.DataFrame:
    cur = conn.execute(sql, params)
    return pd.DataFrame(cur.fetchall(), columns=[d.name for d in cur.description])


def _raise_alerts(ctx: StageContext, alerts: list[Alert]) -> None:
    """Each alert: a step event (step 'alert'), a manifest warning, ctx.alert for exit code 2."""
    for a in alerts:
        ctx.events.step(STAGE, "alert", a.level, a.message, a.to_dict())
        (ctx.critical if a.level == "critical" else ctx.warn)(a.message)
    ctx.alert = ctx.alert or bool(alerts)
    _write_json(ctx, "alerts.json", [a.to_dict() for a in alerts])
    ctx.add_output_file("alerts.json", role="report", rows=len(alerts))


def _alert_detail(alerts: list[Alert]) -> str:
    if not alerts:
        return "no alerts"
    word = "alert" if len(alerts) == 1 else "alerts"
    return f"{len(alerts)} {word}: " + ", ".join(f"{a.rule} {a.level}" for a in alerts)


def run(ctx: StageContext) -> None:
    ctx.folder.mkdir(parents=True, exist_ok=True)
    if ctx.run.run_kind == "scoring":
        _scoring(ctx)
    else:
        _labels(ctx)


# -- scoring runs -------------------------------------------------------------------------------------------------
def _reference(ctx: StageContext, used: dict) -> dict:
    """The registry reference profile of the model stage 6 used, after checking its sha256."""
    rel = f"{used['artifact_dir']}/reference_profile.json"
    path = ctx.paths.base / rel
    if not path.is_file():
        raise StageFailed(f"{rel} is missing")
    digest = sha256_file(path)
    if digest != used["hashes"]["reference_profile.json"]:
        raise StageFailed(f"reference profile sha256 {digest[:8]} differs from model_used.json")
    ctx.record_input({"kind": "file", "path": rel, "sha256": digest, "verified": True})
    return json.loads(path.read_text(encoding="utf-8"))


def _scoring(ctx: StageContext) -> None:
    cfg = ctx.section
    run_id = ctx.run.batch_run_id
    conn = ctx.connect()
    try:
        with ctx.step("drift_data") as s:
            used = json.loads(ctx.input_file(STAGE6, "model_used.json").read_text(encoding="utf-8"))
            report = json.loads(ctx.input_file(STAGE6, "contract_report.json").read_text(encoding="utf-8"))
            profile = _reference(ctx, used)
            metrics = conn.execute(
                "SELECT metrics FROM model_versions WHERE model_version_id = %s", (used["model_version_id"],)
            ).fetchone()[0]
            ctx.record_input(db_entry("model_versions", where=f"model_version_id = {used['model_version_id']}", rows=1))
            rows = _frame(
                conn,
                f"SELECT customer_id, {', '.join(INPUT_COLUMNS)} FROM customers WHERE last_seen_run_id = %s "
                "ORDER BY customer_id",
                (run_id,),
            )
            frame = live_frame(rows) if len(rows) else pd.DataFrame(columns=["customer_id", *INPUT_COLUMNS])
            ctx.record_input(
                db_entry("customers", from_stage=STAGE6, where="last_seen_run_id = this run", rows=len(frame))
            )
            data = data_drift(profile, frame, INPUT_COLUMNS, cfg)
            out = data.copy()
            for col in ("expected_shares", "actual_shares"):
                out[col] = [json.dumps(v) for v in out[col]]
            out.to_csv(ctx.out("data_drift.csv"), index=False)
            top = data.sort_values(["psi", "feature"], ascending=[False, True]).iloc[0]
            n_crit, n_warn = int((data["status"] == "critical").sum()), int((data["status"] == "warning").sum())
            s.detail = (
                f"{len(data)} inputs: {n_crit} critical, {n_warn} warning; max PSI {top['feature']} {top['psi']:.3f}"
            )

        with ctx.step("drift_schema") as s:
            schema = schema_drift(report, profile, frame, LIVE_NULLABLE, cfg)
            pd.DataFrame(
                [
                    {
                        "subject": r["subject"],
                        "metric": r["metric"],
                        "value": r["value"],
                        "reference": r["reference_value"],
                        "status": r["status"],
                    }
                    for r in schema
                ]
            ).to_csv(ctx.out("schema_drift.csv"), index=False)
            by = {(r["subject"], r["metric"]): r for r in schema}
            q = by[("file", "quarantine_rate")]
            unseen = [r for r in schema if r["metric"] == "unseen_share"]
            unseen_max = max(r["value"] for r in unseen)
            added = int(by[("file", "column_added")]["value"])
            s.detail = (
                f"quarantine rate {q['value']:.1%} ({q['status']}); unseen share max {unseen_max:.1%} "
                f"({worst(r['status'] for r in unseen)}); {added} columns added"
            )

        with ctx.step("drift_prediction") as s:
            probs = np.array(
                [
                    r[0]
                    for r in conn.execute(
                        "SELECT churn_probability FROM predictions WHERE batch_run_id = %s ORDER BY prediction_id",
                        (run_id,),
                    )
                ],
                dtype=float,
            )
            ctx.record_input(
                db_entry("predictions", from_stage=STAGE6, where="batch_run_id = this run", rows=len(probs))
            )
            high, scored = conn.execute(
                "SELECT high_count, customers_scored FROM batch_runs WHERE batch_run_id = %s", (run_id,)
            ).fetchone()
            pred = prediction_drift(
                profile, probs, high_count=int(high or 0), scored=int(scored or 0), metrics=metrics, cfg=cfg
            )
            _write_json(ctx, "prediction_drift.json", pred)
            sp, fs = pred["score_psi"], pred["flagged_share"]
            s.detail = (
                f"score PSI {sp['psi']:.3f} ({sp['status']}); flagged share {fs['value']:.1%} vs "
                f"{fs['reference']:.1%} ({fs['ratio']:.2f}x, {fs['status']})"
            )

        with ctx.step("alert") as s:
            alerts = drift_alerts(data, schema, pred, cfg)
            monitor_rows = [
                {
                    "monitor": "data_drift",
                    "subject": r.feature,
                    "metric": "psi",
                    "value": r.psi,
                    "n_rows": r.n_rows,
                    "status": r.status,
                    "details": {"kind": r.kind, "expected_shares": r.expected_shares, "actual_shares": r.actual_shares},
                }
                for r in data.itertuples(index=False)
            ]
            monitor_rows += schema
            monitor_rows += [
                {
                    "monitor": "prediction_drift",
                    "subject": "score",
                    "metric": "psi",
                    "value": sp["psi"],
                    "n_rows": sp["n_rows"],
                    "status": sp["status"],
                    "details": {"expected_shares": sp["expected_shares"], "actual_shares": sp["actual_shares"]},
                },
                {
                    "monitor": "prediction_drift",
                    "subject": "score",
                    "metric": "flagged_share",
                    "value": fs["value"],
                    "reference_value": fs["reference"],
                    "n_rows": sp["n_rows"],
                    "status": fs["status"],
                    "details": {"ratio": fs["ratio"], "high_count": int(high or 0)},
                },
                {
                    "monitor": "prediction_drift",
                    "subject": "score",
                    "metric": "mean_probability",
                    "value": pred["mean_probability"]["value"],
                    "n_rows": sp["n_rows"],
                    "status": pred["mean_probability"]["status"],
                },
            ]
            written = store.insert_monitor_rows(conn, run_id, used["model_version_id"], monitor_rows)
            store.close_drift(conn, run_id, data, len(alerts), drift_alert=any(a.rule in ("A4", "A6") for a in alerts))
            conn.commit()
            _raise_alerts(ctx, alerts)
            s.detail = _alert_detail(alerts)
    finally:
        conn.rollback()  # no-op after the commit in `alert`
        conn.close()

    ctx.add_output_file("data_drift.csv", role="export", rows=len(data), columns=data.shape[1], primary=True)
    ctx.add_output_file("schema_drift.csv", role="export", rows=len(schema))
    ctx.add_output_file("prediction_drift.json", role="report")
    ctx.add_output_db("monitor_results", role="truth", rows_written=written)
    ctx.metrics(
        max_psi=float(top["psi"]),
        max_psi_feature=top["feature"],
        features_warning=n_warn,
        features_critical=n_crit,
        quarantine_rate=q["value"],
        unseen_share_max=unseen_max,
        score_psi=sp["psi"],
        score_psi_status=sp["status"],
        flagged_share=fs["value"],
        flagged_share_reference=fs["reference"],
        mean_probability=pred["mean_probability"]["value"],
        alerts=len(alerts),
    )
    ctx.decision(
        "bands",
        "read from config/pipeline.yaml: stage7-monitoring",
        "config/pipeline.yaml: stage7-monitoring",
        f"psi {cfg['psi']}",
    )
    ctx.set_next(
        NEXT_STAGE,
        [f"{STAGE}/alerts.json", f"{STAGE}/prediction_drift.json", "v_top_at_risk", "v_churn_trend"],
    )


# -- labels runs --------------------------------------------------------------------------------------------------
def _land_outcomes(ctx: StageContext) -> tuple[Path, pd.DataFrame]:
    with ctx.step("land_outcomes") as s:
        if not ctx.options.source_file:
            raise StageFailed("a labels run needs a landed outcomes file")
        path = Path(ctx.options.source_file)
        if not path.is_file():
            raise StageFailed(f"landed file {ctx.paths.rel(path)} not found")
        prefix, as_of = parse_name(path)
        if prefix != "outcomes":
            raise StageFailed(f"{path.name} is not an outcomes file; a labels run takes outcomes_<as_of>.csv only")
        sha = sha256_file(path)
        try:
            raw = pd.read_csv(path, dtype=str, keep_default_na=False)
        except (pd.errors.EmptyDataError, pd.errors.ParserError, UnicodeDecodeError) as exc:
            raise StageFailed(f"{path.name} is unreadable: {exc}") from None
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
            "outcomes_receipt.json",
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
    return path, raw


def _validate_outcomes(ctx: StageContext, path: Path, raw: pd.DataFrame):
    with ctx.step("validate_outcomes") as s:
        result = validate_outcomes(raw)
        if result.missing:
            listed = ", ".join(result.missing)
            rejected = move_rejected(path, ctx.paths.rejected_dir, f"missing column {listed}")
            ctx.events.step(
                STAGE,
                "validate_outcomes",
                "critical",
                f"A2 critical: outcomes file rejected, missing column {listed}",
                {"rule": "A2", "missing": result.missing, "extra": result.extra},
            )
            ctx.add_output_external(rejected, role="moved")
            raise StageFailed(
                f"missing column {listed}: file moved to landing/rejected/", error_type="ContractRejected"
            )
        _write_json(
            ctx,
            "outcomes_contract_report.json",
            {
                "expected_columns": list(OUTCOME_COLUMNS),
                "found_columns": list(raw.columns),
                "extra_columns": result.extra,
                "rows_received": len(raw),
                "rows_valid": len(result.valid),
                "rows_quarantined": len(result.quarantined),
                "failures_per_check": result.failures_per_check,
            },
        )
        s.detail = f"{len(OUTCOME_COLUMNS)} columns present; {len(result.quarantined)} rows fail the contract"
        if len(result.quarantined):
            s.warn()
    return result


def _unknown_rows(result, unknown: pd.DataFrame) -> pd.DataFrame:
    """Quarantine rows for outcome rows whose customer was never landed (check known_customer)."""
    if unknown.empty:
        return pd.DataFrame(columns=QUARANTINE_COLUMNS)
    ids = set(unknown["customer_id"])
    rows = result.valid[result.valid["customer_id"].isin(ids)]
    return pd.DataFrame(
        {
            "row_number": rows["row_number"].astype(int).tolist(),
            "customer_id": rows["customer_id"].tolist(),
            "raw_record": [
                {k: (None if v is None else str(v)) for k, v in r.items()}
                for r in rows[list(OUTCOME_COLUMNS)].to_dict("records")
            ],
            "failed_checks": [
                [{"column": "customer_id", "check": "known_customer", "value": cid}] for cid in rows["customer_id"]
            ],
        },
        columns=QUARANTINE_COLUMNS,
    )


def _perf_rows(conn, labels_run: str, cfg: dict) -> tuple[list[dict], list[dict]]:
    """monitor_results rows and cohort_performance.csv rows for every cohort graded by this labels run. Each
    cohort is graded against the test_scoreable metrics of the model that scored it."""
    monitor, table = [], []
    for c in cohorts_for(conn, labels_run):
        reference = conn.execute(
            "SELECT metrics FROM model_versions WHERE model_version_id = %s", (c["model_version_id"],)
        ).fetchone()[0]["test_scoreable"]
        m = cohort_metrics(c["y"], c["p"], c["threshold"], c["cost_fn"], c["cost_fp"])
        g = grade(m, reference, cfg["performance"])
        for name in PERF_METRICS:
            monitor.append(
                {
                    "monitor": "performance",
                    "cohort_batch_run_id": c["cohort_batch_run_id"],
                    "model_version_id": c["model_version_id"],
                    "subject": c["cohort"],
                    "metric": name,
                    "value": m[name],
                    "reference_value": reference.get(name) if name in g else None,
                    "n_rows": m["n_labelled"],
                    "status": g.get(name, "none"),
                    "details": {"tp": m["tp"], "fp": m["fp"], "fn": m["fn"], "tn": m["tn"]} if name == "recall" else {},
                }
            )
        table.append(
            {
                "cohort_batch_run_id": c["cohort_batch_run_id"],
                "cohort": c["cohort"],
                **{k: m[k] for k in COHORT_COLUMNS[2:13]},
                "recall_status": g.get("recall"),
                "precision_status": g.get("precision"),
            }
        )
    return monitor, table


def _labels(ctx: StageContext) -> None:
    cfg = ctx.section
    run_id = ctx.run.batch_run_id
    path, raw = _land_outcomes(ctx)
    result = _validate_outcomes(ctx, path, raw)
    conn = ctx.connect()
    try:
        with ctx.step("labels") as s:
            windows, unknown = build_windows(conn, result.valid, cfg["label_window_days"])
            unknown_rows = _unknown_rows(result, unknown)
            parts = [f for f in (result.quarantined, unknown_rows) if len(f)]
            quarantined = (
                pd.concat(parts, ignore_index=True).sort_values("row_number")
                if parts
                else pd.DataFrame(columns=QUARANTINE_COLUMNS)
            )
            insert_quarantine(conn, run_id, quarantined)
            loaded, skipped = store.insert_outcomes(conn, run_id, windows, cfg["outcome_source"])
            deactivated = store.deactivate_churned(conn, run_id)
            outcomes = _frame(
                conn,
                "SELECT customer_id, prediction_id, window_start, window_end, churned, churn_date FROM "
                "customer_outcomes WHERE labels_batch_run_id = %s ORDER BY customer_id",
                (run_id,),
            )
            outcomes.to_csv(ctx.out("outcomes_loaded.csv"), index=False)
            linked = int(windows["prediction_id"].notna().sum())
            unlinked = len(windows) - linked
            s.detail = (
                f"{len(windows)} windows: {linked} linked, {unlinked} unlinked; {loaded} loaded, {skipped} skipped; "
                f"{deactivated} customers deactivated"
            )
            if len(unknown):
                s.warn()
                ctx.warn(f"{len(unknown)} outcome rows name a customer that was never landed: quarantined")

        with ctx.step("performance") as s:
            perf_rows, table = _perf_rows(conn, run_id, cfg)
            pd.DataFrame(table, columns=COHORT_COLUMNS).to_csv(ctx.out("cohort_performance.csv"), index=False)
            if not table:
                s.detail = "no cohort received outcomes in this run"
            else:
                parts = [
                    f"{t['cohort']} recall {t['recall'] if t['recall'] is None else round(t['recall'], 3)} "
                    f"({t['recall_status']}), precision "
                    f"{t['precision'] if t['precision'] is None else round(t['precision'], 3)} "
                    f"({t['precision_status']}), {t['n_churned']} churners"
                    for t in table
                ]
                word = "cohort" if len(table) == 1 else "cohorts"
                s.detail = f"{len(table)} {word} graded: " + "; ".join(parts)

        with ctx.step("alert") as s:
            alerts = performance_alerts([{**r, "cohort": r["subject"]} for r in perf_rows])
            written = store.insert_monitor_rows(conn, run_id, None, perf_rows)
            store.close_outcomes(
                conn,
                run_id,
                received=len(raw),
                quarantined=len(quarantined),
                loaded=loaded,
                skipped=skipped,
                alerts=len(alerts),
            )
            conn.commit()
            moved = move_processed(path, ctx.paths.processed_dir(ctx.run.run_id))
            _raise_alerts(ctx, alerts)
            s.detail = _alert_detail(alerts)
    finally:
        conn.rollback()  # no-op after the commit in `alert`
        conn.close()

    for name in ("outcomes_receipt.json", "outcomes_contract_report.json"):
        ctx.add_output_file(name, role="report")
    ctx.add_output_file("outcomes_loaded.csv", role="export", rows=len(outcomes), primary=True)
    ctx.add_output_file("cohort_performance.csv", role="export", rows=len(table))
    ctx.add_output_db("customer_outcomes", role="truth", rows_written=loaded)
    ctx.add_output_db("monitor_results", role="truth", rows_written=written)
    ctx.add_output_db("customers", role="truth", rows_written=deactivated)
    ctx.add_output_db("quarantine_rows", role="truth", rows_written=len(quarantined))
    ctx.add_output_external(moved, role="moved")
    ctx.metrics(
        rows_received=len(raw),
        rows_quarantined=len(quarantined),
        linked=linked,
        unlinked=unlinked,
        outcomes_loaded=loaded,
        outcomes_skipped=skipped,
        deactivated=deactivated,
        cohorts_graded=len(table),
        alerts=len(alerts),
    )
    ctx.decision(
        "label window",
        f"{cfg['label_window_days']} days from the prediction as_of, or before observed_through when unlinked",
        "config/pipeline.yaml: stage7-monitoring",
        f"{linked} linked, {unlinked} unlinked",
    )
    ctx.set_next(
        NEXT_STAGE,
        [f"{STAGE}/alerts.json", f"{STAGE}/cohort_performance.csv", "v_cohort_performance", "v_churn_trend"],
    )
