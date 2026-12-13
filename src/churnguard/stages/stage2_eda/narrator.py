"""Plain-English bands, p-value verdicts and one-line sentences for the stage 2 tests.

Port of V1:src/ml/eda/reporting/narrator.py:25-100 (bands and p thresholds 1e-4, 0.01, 0.05). No em dashes.
"""

from __future__ import annotations

from collections.abc import Sequence


def band(value: float, edges: Sequence[float], labels: Sequence[str]) -> str:
    """labels[i] for the first edge with abs(value) < edges[i]; the last label otherwise.

    len(labels) = len(edges) + 1.
    """
    a = abs(value)
    for edge, label in zip(edges, labels, strict=False):
        if a < edge:
            return label
    return labels[-1]


def p_verdict(p: float) -> str:
    """'highly significant' p < 1e-4, 'very significant' < 0.01, 'significant' < 0.05, else 'not significant'."""
    if p < 1e-4:
        return "highly significant"
    if p < 0.01:
        return "very significant"
    if p < 0.05:
        return "significant"
    return "not significant"


def numeric_sentence(feature: str, d: float, p: float, effect_band: str) -> str:
    """One plain sentence, e.g. 'tenure_months: churners differ from stayers with a large effect (Cohen's d -1.01),
    highly significant (p = 1.02e-46).' No em dashes."""
    return (
        f"{feature}: churners differ from stayers with a {effect_band} effect (Cohen's d {d:+.2f}), "
        f"{p_verdict(p)} (p = {p:.3g})."
    )


def categorical_sentence(feature: str, v: float, p: float, effect_band: str) -> str:
    """One plain sentence, e.g. 'complain: a strong association with churn (Cramer's V 0.284), highly significant
    (p = 2.52e-27).' No em dashes."""
    return f"{feature}: a {effect_band} association with churn (Cramer's V {v:.3f}), {p_verdict(p)} (p = {p:.3g})."
