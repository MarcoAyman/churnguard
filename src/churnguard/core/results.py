"""README numbers from real runs only: collect() reads the production model, the dataset its training run saw
(stage 0 and stage 1 manifests), the last scoring run and the last graded cohort; render() turns that into the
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
METRIC_BLOCKS = ("val_scoreable", "test", "test_scoreable")
INGEST, CLEANING = "stage0-ingest", "stage1-data_cleaning"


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
        }
    return None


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
        'SELECT v.run_dir, v.n_labelled, v.n_churned, v.recall, v."precision", v.business_cost_eur '
        "FROM v_cohort_performance v JOIN batch_runs b ON b.batch_run_id = v.cohort_batch_run_id "
        "WHERE b.status = 'completed' ORDER BY v.as_of_date DESC LIMIT 1",
    )
    metrics = model["metrics"]
    return {
        "format": FORMAT,
        "dataset": _dataset(conn, paths, model["trained_by"]),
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
        },
        "last_scoring": None
        if scoring is None
        else {k: (float(v) if k == "max_psi" and v is not None else v) for k, v in scoring.items()},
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
            "",
        ]
    m = results["model"]
    lines += [
        "| Model | Value |",
        "|---|---|",
        f"| Production version | {m['version']} |",
        f"| Decision threshold | {_fmt(m['threshold'])} ({m['threshold_method']}) |",
        f"| Rows train / val / test | {_fmt(m['rows']['train'])} / {_fmt(m['rows']['val'])} / "
        f"{_fmt(m['rows']['test'])} |",
    ]
    for block in METRIC_BLOCKS:
        if block in m:
            b = m[block]
            lines.append(
                f"| {block} AUC / recall / precision | {_fmt(b.get('auc_roc'))} / {_fmt(b.get('recall'))} / "
                f"{_fmt(b.get('precision'))} |"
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
    c = results["last_cohort"]
    if c:
        lines += [
            "",
            "| Last graded cohort (simulated outcomes) | Value |",
            "|---|---|",
            f"| Cohort | `{c['run_dir']}` |",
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
