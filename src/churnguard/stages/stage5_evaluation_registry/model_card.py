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
            "distinct models in stage 5 (a rerun of the same frozen model is not a new look; every --tune version "
            "is; its numbers never choose a model or a threshold).",
            "",
        ]
    if selection is not None:
        lines += _selection_lines(selection)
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
