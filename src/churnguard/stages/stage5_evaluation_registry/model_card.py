"""Model card (markdown) written by stage 5 for every trained model."""

from __future__ import annotations

from collections.abc import Mapping, Sequence

ROWS = (
    ("AUC", "auc_roc", "{:.4f}"),
    ("recall", "recall", "{:.4f}"),
    ("precision", "precision", "{:.4f}"),
    ("PR AUC", "pr_auc", "{:.4f}"),
    ("Brier", "brier_score", "{:.4f}"),
    ("flagged", "flagged", "{:,}"),
    ("cost (EUR)", "cost_eur", "{:,}"),
)


def _cell(block: Mapping, key: str, fmt: str) -> str:
    return fmt.format(block[key]) if key in block and block[key] is not None else "n/a"


def render_model_card(
    *,
    version: str,
    trained_by: str,
    n_inputs: int,
    cost: Mapping,
    metrics: Mapping,
    threshold: float,
    medium_floor: float,
    leak: str,
    attribution: str,
    top_features: Sequence[str],
    stage: str,
    test_looks: int | None = None,
    limits: Sequence[str] = (),
    selection: Mapping | None = None,
    raw_rows: int | None = None,
) -> str:
    """Markdown: title, stage, the run that trained it, input count, data (attribution + leak), threshold and tiers,
    val and test tables, the test-look count, top features, limits (the computed `limits` lines, then cost and
    scope). cost = {'false_negative', 'false_positive'} in EUR (an assumption)."""
    val, test = metrics.get("val", {}), metrics.get("test", {})
    lines = [
        f"# ChurnGuard model {version}",
        "",
        f"- Registry stage: {stage}",
        f"- Trained by run: {trained_by}",
        f"- Algorithm: XGBoost (gradient boosted trees), {n_inputs} inputs from the feature bundle",
        "",
        "## Data",
        "",
        attribution.strip(),
        "",
        f"Duplicate-customer leak: {leak}.",
        "",
        "## Threshold and risk tiers",
        "",
        f"- Decision threshold: {threshold:.4f} (chosen on the validation split)",
        f"- High risk: probability >= {threshold:.4f}",
        f"- Medium risk: probability >= {medium_floor:.4f}",
        f"- Low risk: probability below {medium_floor:.4f}",
        "",
        "## Metrics",
        "",
        "| metric | validation | test |",
        "|---|---|---|",
    ]
    lines += [f"| {label} | {_cell(val, key, fmt)} | {_cell(test, key, fmt)} |" for label, key, fmt in ROWS]
    lines += [
        "",
        "The gates are decided on validation; the test split is looked at once per run, after the decision.",
        "",
    ]
    if test_looks is not None:
        lines += [
            f"Test once is a convention, not a lock: this dataset's test split has been read by {test_looks} "
            f"distinct model{'' if test_looks == 1 else 's'} in stage 5 (a rerun of the same frozen model is not a "
            "new look; every --tune version is; its numbers never choose a model or a threshold).",
            "",
        ]
    if selection is not None:
        lines += _selection_lines(selection, raw_rows)
    lines += ["## Top features (mean absolute SHAP on train)", ""]
    lines += [f"{i}. {name}" for i, name in enumerate(top_features, start=1)]
    lines += [
        "",
        "## Limits",
        "",
        *(f"- {line}" for line in limits),
        f"- Cost figures are an assumption: {cost['false_negative']:g} EUR per missed churner, "
        f"{cost['false_positive']:g} EUR per retention offer.",
        "- Trained on one public dataset; the model is not validated on other shops.",
        "",
    ]
    return "\n".join(lines)


def _selection_lines(sel: Mapping, raw_rows: int | None) -> list[str]:
    """'Parameter selection' section from config stage4-training.selection: both candidates on validation."""
    lines = [
        "## Parameter selection",
        "",
        f"One --tune run on this train split (5-fold CV) reached a best mean CV recall of {sel['tune_cv_recall']:.3f} "
        "at the precision floor. Both candidates were compared on validation before the single test look:",
        "",
        "| candidate | val AUC | val recall | val precision | threshold |",
        "|---|---|---|---|---|",
    ]
    for name, c in sel["candidates"].items():
        label = f"{name} (chosen)" if name == sel["chosen"] else name
        lines.append(
            f"| {label} | {c['auc']:.4f} | {c['recall']:.4f} ({c['hits']}/{c['churners']}) | {c['precision']:.4f} | "
            f"{c['threshold']:.4f} |"
        )
    hits = [c["hits"] for c in sel["candidates"].values()]
    margin = max(hits) - min(hits)
    rows = f"{raw_rows:,}-row " if raw_rows else ""
    lines += [
        "",
        f"The {sel['chosen']} params were frozen; the margin is {margin} churner{'' if margin == 1 else 's'}. "
        f"The v1 params come from an Optuna search on the leaky {rows}v1 data (duplicate copies included). "
        "Validation chose both the params and the threshold, so validation metrics are optimistic; the test split "
        "is the only unbiased figure. The tune run's stage 5 also scored the test split: those outputs were "
        "computed in a separate throwaway test database (insert-only) and never read or used; the look count above "
        "counts only the database this run wrote to. Params, threshold and gates were locked before the test look; "
        "the test numbers are published as they came, with no re-selection.",
        "",
    ]
    if sel.get("trials"):
        lines += [
            f"Evidence: a seeded rerun of the same --tune (stages 0 to 4, so no test look) reproduced the tuned row "
            f"above exactly; its trials are in {sel['trials']}.",
            "",
        ]
    return lines
