"""README numbers from real runs only: collect() reads the production model, the dataset its training run saw
(stage 0 and stage 1 manifests), the last scoring run, the scoring runs of v_churn_trend and the last graded
cohort; render() turns that into the
README block; `report-numbers --write` saves docs/results/latest.json and replaces the block between the
markers. Nothing here is typed by hand: a missing source shows as n/a."""

from __future__ import annotations

import json
from collections.abc import Mapping
from pathlib import Path

from churnguard.core.paths import Paths

BEGIN, END = "<!-- results:begin -->", "<!-- results:end -->"
FORMAT = "churnguard.results/1"
METRIC_KEYS = ("auc_roc", "recall", "precision", "n_samples", "n_churned", "flagged")
METRIC_BLOCKS = ("val", "val_scoreable", "test", "test_scoreable")
INGEST, CLEANING = "stage0-ingest", "stage1-data_cleaning"
# Shown under the scoring-runs table and on the console's Monitoring page; it must stay free of numbers.
STEADY_NOTE = (
    "steady keeps behaviour and acquisition constant, but the simulated base is a closed cohort that gains a month "
    "of tenure per drop, so tenure PSI rises until A4 fires. The flagged-share reference is the out-of-sample "
    "scores of the scoreable train and val customers (train out of fold); a month monitored before that reference "
    "was compared with the val customers alone and raised the flagged-share alert as well"
)


def _one(conn, sql: str, params: tuple | None = None) -> dict | None:
    cur = conn.execute(sql, params)
    row = cur.fetchone()
    return None if row is None else dict(zip([d.name for d in cur.description], row, strict=True))


def _metrics(run_folder: Path, stage: str) -> dict | None:
    path = run_folder / stage / "manifest.json"
    if not path.exists():
        return None
    return json.loads(path.read_text(encoding="utf-8")).get("metrics", {})


def _dataset(conn, paths: Paths, trained_by: str | None) -> dict | None:
    """Stage 0 and 1 metrics of the production model's training run; when its folder is gone, of the newest
    completed training run that still has both manifests. None when no run folder has them."""
    rows = conn.execute(
        "SELECT run_dir FROM batch_runs WHERE run_type = 'training' AND run_dir IS NOT NULL "
        "AND (batch_run_id::text = %s OR status = 'completed') "
        "ORDER BY (batch_run_id::text = %s) DESC, completed_at DESC NULLS LAST",
        (trained_by, trained_by),
    ).fetchall()
    for (run_dir,) in rows:
        ingest, cleaning = _metrics(paths.base / run_dir, INGEST), _metrics(paths.base / run_dir, CLEANING)
        if ingest is None or cleaning is None:
            continue
        return {
            "run_dir": run_dir,
            "raw_rows": ingest.get("rows"),
            "raw_churned": ingest.get("churned"),
            "copies_removed": cleaning.get("copies_removed"),
            "customers": cleaning.get("rows_out"),
            "train_rows": cleaning.get("train_rows"),
            "val_rows": cleaning.get("val_rows"),
            "test_rows": cleaning.get("test_rows"),
            "churn_rate": cleaning.get("churn_rate"),
            **_tenure0_churners(conn),
        }
    return None


def _tenure0_churners(conn) -> dict:
    """Churners of the production model's dataset with tenure 0: they go to onboarding and are never scored."""
    row = _one(
        conn,
        "SELECT count(*) FILTER (WHERE t.churned AND t.tenure_months = 0) AS tenure0_churners, "
        "count(*) FILTER (WHERE t.churned) AS churners FROM training_rows t JOIN model_versions m "
        "ON m.data_source_sha256 = t.dataset_sha256 WHERE m.stage = 'production'",
    )
    return row or {}


def _test_bounds(paths: Paths, dataset: dict | None) -> dict | None:
    """The training run's single test look against the recall target and precision floor met on validation."""
    if not dataset:
        return None
    path = paths.base / dataset["run_dir"] / "stage5-evaluation_registry" / "test_metrics.json"
    if not path.exists():
        return None
    floors = json.loads(path.read_text(encoding="utf-8"))["floors_on_test"]
    return {k: {f: floors[k][f] for f in ("value", "bound", "met")} for k in ("recall", "precision")}


def collect(conn, paths: Paths | None = None) -> dict:
    paths = paths or Paths.from_env()
    model = _one(
        conn,
        "SELECT version, decision_threshold, medium_floor, threshold_method, metrics, train_rows, val_rows, "
        "test_rows, trained_by_run_id::text AS trained_by FROM model_versions WHERE stage = 'production'",
    )
    if model is None:
        raise RuntimeError("no production model: nothing to report")
    scoring = _one(
        conn,
        "SELECT run_dir, as_of_date::text, rows_received, rows_quarantined, customers_scored, onboarding_count, "
        "high_count, medium_count, low_count, max_psi, max_psi_feature, alerts_raised FROM batch_runs "
        "WHERE run_type = 'scoring' AND status = 'completed' ORDER BY completed_at DESC LIMIT 1",
    )
    # Only cohorts of completed scoring runs: a reaped or failed run may have written predictions before it
    # stopped, but it never produced its call list.
    cohort = _one(
        conn,
        'SELECT v.run_dir, m.version AS model_version, v.n_labelled, v.n_churned, v.recall, v."precision", '
        "v.business_cost_eur FROM v_cohort_performance v "
        "JOIN batch_runs b ON b.batch_run_id = v.cohort_batch_run_id "
        "JOIN model_versions m ON m.model_version_id = v.model_version_id "
        "WHERE b.status = 'completed' ORDER BY v.as_of_date DESC LIMIT 1",
    )
    trend = conn.execute(
        "SELECT as_of_date::text, customers_scored, share_high, max_psi, max_psi_feature, alerts_raised "
        "FROM v_churn_trend ORDER BY completed_at"
    )
    names = [d.name for d in trend.description]
    scoring_runs = [
        {
            k: (float(v) if k in ("share_high", "max_psi") and v is not None else v)
            for k, v in zip(names, row, strict=True)
        }
        for row in trend.fetchall()
    ]
    metrics = model["metrics"]
    dataset = _dataset(conn, paths, model["trained_by"])
    return {
        "format": FORMAT,
        "dataset": dataset,
        "model": {
            "version": model["version"],
            "threshold": model["decision_threshold"],
            "medium_floor": model["medium_floor"],
            "threshold_method": model["threshold_method"],
            "rows": {"train": model["train_rows"], "val": model["val_rows"], "test": model["test_rows"]},
            **{
                block: {k: metrics[block][k] for k in METRIC_KEYS if k in metrics[block]}
                for block in METRIC_BLOCKS
                if block in metrics
            },
            "test_bounds": _test_bounds(paths, dataset),
        },
        "last_scoring": None
        if scoring is None
        else {k: (float(v) if k == "max_psi" and v is not None else v) for k, v in scoring.items()},
        "scoring_runs": scoring_runs,
        "last_cohort": None
        if cohort is None
        else {k: (float(v) if k == "business_cost_eur" and v is not None else v) for k, v in cohort.items()},
    }


def _fmt(value) -> str:
    if value is None:
        return "n/a"
    if isinstance(value, bool):
        return str(value)
    if isinstance(value, float):
        return f"{value:.4f}"
    return f"{value:,}" if isinstance(value, int) else str(value)


def render(results: Mapping) -> str:
    lines: list[str] = []
    d = results.get("dataset")
    if d:
        lines += [
            "| Dataset (from the production model's training run) | Value |",
            "|---|---|",
            f"| Training run | `{d['run_dir']}` |",
            f"| Kaggle rows read (stage 0) | {_fmt(d['raw_rows'])} |",
            f"| Duplicate copies removed (stage 1) | {_fmt(d['copies_removed'])} |",
            f"| Unique customers kept | {_fmt(d['customers'])} |",
            f"| Split train / val / test | {_fmt(d['train_rows'])} / {_fmt(d['val_rows'])} / {_fmt(d['test_rows'])} |",
            f"| Churn rate | {_fmt(d['churn_rate'])} |",
        ]
        if d.get("churners") is not None:
            lines.append(
                f"| Tenure-0 churners (onboarding, never scored) | {_fmt(d['tenure0_churners'])} of "
                f"{_fmt(d['churners'])} |"
            )
        lines.append("")
    m = results["model"]
    lines += [
        "| Model | Value |",
        "|---|---|",
        f"| Production version | {m['version']} |",
        f"| Decision threshold | {_fmt(m['threshold'])} ({m['threshold_method']}) |",
    ]
    for block in METRIC_BLOCKS:
        if block in m:
            b = m[block]
            lines.append(
                f"| {block} AUC / recall / precision | {_fmt(b.get('auc_roc'))} / {_fmt(b.get('recall'))} / "
                f"{_fmt(b.get('precision'))} |"
            )
    bounds = m.get("test_bounds")
    if bounds:
        lines.append(
            "| Test vs the bounds met on val | "
            + "; ".join(
                f"{k} {_fmt(bounds[k]['value'])} vs {bounds[k]['bound']:.2f}: {'met' if bounds[k]['met'] else 'missed'}"
                for k in ("recall", "precision")  # fixed order: latest.json is written with sorted keys
            )
            + " |"
        )
    s = results["last_scoring"]
    if s:
        lines += [
            "",
            "| Last scoring run (simulated month) | Value |",
            "|---|---|",
            f"| Run | `{s['run_dir']}` (as of {s['as_of_date']}) |",
            f"| Rows received / quarantined | {_fmt(s['rows_received'])} / {_fmt(s['rows_quarantined'])} |",
            f"| Scored / onboarding | {_fmt(s['customers_scored'])} / {_fmt(s['onboarding_count'])} |",
            f"| HIGH / MEDIUM / LOW | {_fmt(s['high_count'])} / {_fmt(s['medium_count'])} / {_fmt(s['low_count'])} |",
            f"| Max PSI | {_fmt(s['max_psi'])} ({s['max_psi_feature']}) |",
            f"| Alerts | {_fmt(s['alerts_raised'])} |",
        ]
    runs = results.get("scoring_runs")
    if runs:
        lines += [
            "",
            "| Scoring runs (v_churn_trend) | Scored | Share HIGH | Max PSI (feature) | Alerts |",
            "|---|---|---|---|---|",
        ]
        lines += [
            f"| {r['as_of_date']} | {_fmt(r['customers_scored'])} | {_fmt(r['share_high'])} | "
            f"{_fmt(r['max_psi'])} ({r['max_psi_feature']}) | {_fmt(r['alerts_raised'])} |"
            for r in runs
        ]
        lines += ["", f"Note: {STEADY_NOTE}."]
    c = results["last_cohort"]
    if c:
        lines += [
            "",
            "| Last graded cohort (simulated outcomes) | Value |",
            "|---|---|",
            f"| Cohort | `{c['run_dir']}` |",
            f"| Scored by | {c['model_version']} |",
            f"| Labelled / churned | {_fmt(c['n_labelled'])} / {_fmt(c['n_churned'])} |",
            f"| Recall / precision | {_fmt(c['recall'])} / {_fmt(c['precision'])} |",
        ]
    return "\n".join(lines)


def replace_block(text: str, block: str) -> str:
    if BEGIN not in text or END not in text:
        raise ValueError(f"README has no {BEGIN} ... {END} markers")
    head, _, rest = text.partition(BEGIN)
    _, _, tail = rest.partition(END)
    return f"{head}{BEGIN}\n{block}\n{END}{tail}"
