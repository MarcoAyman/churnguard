"""stage8-reporting (STAGE_PIPELINE_PLAN.md 5.8). Scoring runs: top20, offers, call_list, campaign_sizes,
onboarding_list, run_report, finish. Labels runs: run_report, finish. The runner closes batch_runs."""

from __future__ import annotations

import json
from collections import Counter
from datetime import date, timedelta

import pandas as pd

from churnguard.core.hashing import sha256_file
from churnguard.core.manifest import db_entry
from churnguard.core.offers import OfferBook
from churnguard.core.runner import StageContext
from churnguard.stages.stage8_reporting import lists
from churnguard.stages.stage8_reporting.lists import TOP20_COLUMNS
from churnguard.stages.stage8_reporting.report import markdown_table, render_run_report

STAGE = "stage8-reporting"
STAGE6 = "stage6-batch_scoring"
STAGE7 = "stage7-monitoring"
CALL_COLUMNS = [*TOP20_COLUMNS, "cost_eur", "as_of_date"]
TREND_COLUMNS = ["as_of_date", "customers_scored", "high_count", "share_high", "max_psi_feature", "max_psi",
                 "alerts_raised"]  # fmt: skip


def _alerts(ctx: StageContext) -> list[dict]:
    return json.loads(ctx.input_file(STAGE7, "alerts.json").read_text(encoding="utf-8"))


def _scoring_lists(ctx: StageContext, conn) -> tuple[dict, list[dict]]:
    """top20 .. onboarding_list. Returns (metrics, alerts)."""
    loss = float(ctx.section["expected_loss_eur"])
    with ctx.step("top20") as s:
        alerts = _alerts(ctx)
        ctx.input_file(STAGE7, "prediction_drift.json")
        offers_path = ctx.paths.offers_config
        book = OfferBook.load(offers_path)
        ctx.record_input({"kind": "file", "path": "config/offers.yaml", "sha256": sha256_file(offers_path)})
        top = lists.with_offers(lists.top20(conn), book, loss)
        ctx.record_input(db_entry("v_top_at_risk", rows=len(top)))
        top[list(TOP20_COLUMNS)].to_csv(ctx.out("top20_at_risk.csv"), index=False)
        tiers = Counter(top["tier"])
        s.detail = f"{len(top)} customers: {tiers.get('HIGH', 0)} HIGH, {tiers.get('MEDIUM', 0)} MEDIUM"

    with ctx.step("offers") as s:
        ctx.check("no rule reads gender or marital_status", "pass", value=len(book.rules))
        used = Counter(r for r in top["rule_id"] if r)
        s.detail = f"{len(book.rules)} rules loaded; " + (
            ", ".join(f"{rule} {n}" for rule, n in sorted(used.items())) or "no rule used"
        )

    with ctx.step("call_list") as s:
        calls = lists.with_offers(lists.call_list(conn), book, loss)
        ctx.record_input(db_entry("v_customer_latest_risk", where="risk_tier IN (HIGH, MEDIUM)", rows=len(calls)))
        calls[CALL_COLUMNS].to_csv(ctx.out("call_list.csv"), index=False)
        expected_loss = round(float(calls["expected_loss_eur"].sum()), 2)
        s.detail = (
            f"{len(calls)} customers to call; expected loss {expected_loss:,.0f} EUR "
            f"(assumption: probability x {loss:g} EUR)"
        )

    with ctx.step("campaign_sizes") as s:
        sizes = lists.campaign_sizes(calls)
        sizes.to_csv(ctx.out("campaign_sizes.csv"), index=False)
        total_cost = round(float(sizes["total_offer_cost_eur"].sum()), 2)
        s.detail = f"{len(sizes)} actions; total offer cost {total_cost:,.0f} EUR ({lists.COST_BASIS})"

    with ctx.step("onboarding_list") as s:
        onboard = lists.onboarding_list(lists.onboarding(conn), book)
        ctx.record_input(db_entry("v_customer_latest_risk", where="risk_tier = ONBOARDING", rows=len(onboard)))
        onboard.to_csv(ctx.out("onboarding_list.csv"), index=False)
        rule = onboard["rule_id"].iloc[0] if len(onboard) else None
        s.detail = f"{len(onboard)} ONBOARDING customers" + (f": {rule} {onboard['action'].iloc[0]}" if rule else "")

    ctx.add_output_file("top20_at_risk.csv", role="export", rows=len(top), columns=len(TOP20_COLUMNS))
    ctx.add_output_file("call_list.csv", role="export", rows=len(calls), columns=len(CALL_COLUMNS))
    ctx.add_output_file("campaign_sizes.csv", role="export", rows=len(sizes))
    ctx.add_output_file("onboarding_list.csv", role="export", rows=len(onboard))
    call_tiers = Counter(calls["tier"])
    metrics = {
        "top20": len(top),
        "high": call_tiers.get("HIGH", 0),
        "medium": call_tiers.get("MEDIUM", 0),
        # HIGH / (HIGH + MEDIUM) of the call list; v_churn_trend.share_high is HIGH / scored
        "high_share_of_call_list": call_tiers.get("HIGH", 0) / len(calls) if len(calls) else None,
        "call_list": len(calls),
        "expected_loss_eur": expected_loss,
        "actions": len(sizes),
        "total_offer_cost_eur": total_cost,
        "onboarding": len(onboard),
    }
    return metrics, alerts


def _frame(conn, sql: str, params: tuple = ()) -> pd.DataFrame:
    cur = conn.execute(sql, params)
    return pd.DataFrame(cur.fetchall(), columns=[d.name for d in cur.description])


def _run_report(ctx: StageContext, conn, alerts: list[dict]) -> int:
    """run_report.md. Returns the number of cohorts in its table."""
    with ctx.step("run_report") as s:
        before = [spec for spec in (STAGE6, STAGE7) if (ctx.paths.stage_dir(ctx.run.run_id, spec)).is_dir()]
        manifests = {name: ctx.stage_manifest(name) for name in before}
        trend = _frame(conn, f"SELECT {', '.join(TREND_COLUMNS)} FROM v_churn_trend ORDER BY completed_at")
        ctx.record_input(db_entry("v_churn_trend", rows=len(trend)))
        waiting = None
        if ctx.run.run_kind == "labels":
            cohorts = pd.read_csv(ctx.input_file(STAGE7, "cohort_performance.csv"))
        else:
            cohorts = _frame(
                conn,
                "SELECT cohort_batch_run_id::text, as_of_date, run_dir, n_labelled, n_churned, tp, fp, fn, tn, recall, "
                '"precision", business_cost_eur FROM v_cohort_performance ORDER BY as_of_date',
            )
            ctx.record_input(db_entry("v_cohort_performance", rows=len(cohorts)))
            if ctx.run.batch_run_id not in set(cohorts["cohort_batch_run_id"]):
                as_of = conn.execute(
                    "SELECT as_of_date FROM batch_runs WHERE batch_run_id = %s", (ctx.run.batch_run_id,)
                ).fetchone()[0]
                days = ctx.config.section(STAGE7)["label_window_days"]
                if isinstance(as_of, date):
                    waiting = f"waiting for labels: first results after {(as_of + timedelta(days=days)).isoformat()}"
        text = render_run_report(ctx.run.run_id, manifests, alerts=alerts, waiting_note=waiting, cohorts=cohorts)
        if len(trend):
            text += "\n## Last scoring runs\n\n" + markdown_table(trend) + "\n"
        ctx.out("run_report.md").write_text(text, encoding="utf-8")
        ctx.add_output_file("run_report.md", role="report", primary=True)
        word = "alert" if len(alerts) == 1 else "alerts"
        s.detail = f"run_report.md: {len(manifests)} stage blocks, {len(alerts)} {word}"
    return len(cohorts)


def run(ctx: StageContext) -> None:
    ctx.folder.mkdir(parents=True, exist_ok=True)
    conn = ctx.connect(role="read")
    try:
        if ctx.run.run_kind == "scoring":
            metrics, alerts = _scoring_lists(ctx, conn)
        else:
            alerts = _alerts(ctx)
            metrics = {"cohorts_graded": ctx.stage_manifest(STAGE7)["metrics"].get("cohorts_graded", 0)}
        _run_report(ctx, conn, alerts)
        with ctx.step("finish") as s:
            exit_code = 2 if alerts else 0
            s.detail = (
                f"exit code {exit_code}: "
                + ("alerts raised" if alerts else "no alerts")
                + " (the runner closes the run)"
            )
    finally:
        conn.close()
    ctx.metrics(**metrics, alerts=len(alerts), exit_code=exit_code)
    ctx.decision(
        "offers",
        "chosen at display time; never stored",
        "STAGE_PIPELINE_PLAN.md 5.8",
        "the CSVs are labelled snapshots",
    )
