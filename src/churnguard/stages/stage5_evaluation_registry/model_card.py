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
    run_id: str,
    metrics: Mapping,
    threshold: float,
    medium_floor: float,
    leak: str,
    attribution: str,
    top_features: Sequence[str],
    stage: str,
) -> str:
    """Markdown: title, stage, run, data (attribution + leak), threshold and tiers, val and test tables, top
    features, limits (cost figures are an assumption: 150 EUR per missed churner, 15 EUR per offer)."""
    val, test = metrics.get("val", {}), metrics.get("test", {})
    lines = [
        f"# ChurnGuard model {version}",
        "",
        f"- Registry stage: {stage}",
        f"- Trained by run: {run_id}",
        "- Algorithm: XGBoost (gradient boosted trees), 38 inputs from the feature bundle",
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
        "The gates are decided on validation; the test split is looked at once, after the decision.",
        "",
        "## Top features (mean absolute SHAP on train)",
        "",
    ]
    lines += [f"{i}. {name}" for i, name in enumerate(top_features, start=1)]
    lines += [
        "",
        "## Limits",
        "",
        "- Cost figures are an assumption: 150 EUR per missed churner, 15 EUR per retention offer.",
        "- Customers with tenure 0 are not scored (they go to onboarding).",
        "- Trained on one public dataset; the model is not validated on other shops.",
        "",
    ]
    return "\n".join(lines)
