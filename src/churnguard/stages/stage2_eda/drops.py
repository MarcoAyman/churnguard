"""Drop candidates: the written stage 2 step 7 rule (plan section 0.5, conflict 2: numeric and categorical), plus the
design's other three: any strong correlation pair, VIF above the limit, zero variance on train."""

from __future__ import annotations

from collections.abc import Mapping, Sequence

import pandas as pd

COLUMNS = ["feature", "reasons", "rule", "kind", "p_value", "effect_size"]


def drop_candidates(
    numeric: pd.DataFrame,
    categorical: pd.DataFrame,
    *,
    alpha: float,
    d_small: float,
    v_weak: float,
    pairs: Sequence[Mapping] = (),
    corr_strong: float | None = None,
    vif: Mapping[str, float] | None = None,
    vif_limit: float | None = None,
    variances: Mapping[str, float] | None = None,
) -> pd.DataFrame:
    """One row per flagged feature (numeric first, input order kept); 'reasons' holds the measured evidence and
    'rule' the written rule, '; '-joined when several rules fire. Numeric: p >= alpha and |d| < d_small.
    Categorical: p >= alpha and V < v_weak. Any feature: |r| >= corr_strong in pairs, VIF > vif_limit,
    variance 0. kind, p_value and effect_size (d or V) follow."""
    hits: dict[str, list[tuple[str, str]]] = {}
    info: dict[str, tuple[str, float, float]] = {}
    for r in numeric.itertuples(index=False):
        info[r.feature] = ("numeric", float(r.p_value), float(r.cohens_d))
        if r.p_value >= alpha and abs(r.cohens_d) < d_small:
            reason = f"p {r.p_value:.2g} >= {alpha:g} and |d| {abs(r.cohens_d):.3f} < {d_small:g}"
            hits.setdefault(r.feature, []).append((reason, f"p >= {alpha:g} and |d| < {d_small:g}"))
    for r in categorical.itertuples(index=False):
        info[r.feature] = ("categorical", float(r.p_value), float(r.cramers_v))
        if r.p_value >= alpha and r.cramers_v < v_weak:
            reason = f"p {r.p_value:.2g} >= {alpha:g} and V {r.cramers_v:.3f} < {v_weak:g}"
            hits.setdefault(r.feature, []).append((reason, f"p >= {alpha:g} and V < {v_weak:g}"))
    for p in pairs:
        if corr_strong is not None and abs(p["pearson_r"]) >= corr_strong:
            for a, b in ((p["feature_a"], p["feature_b"]), (p["feature_b"], p["feature_a"])):
                reason = f"|r| {abs(p['pearson_r']):.3f} >= {corr_strong:g} with {b}"
                hits.setdefault(a, []).append((reason, f"|r| >= {corr_strong:g}"))
    for f, v in (vif or {}).items():
        if vif_limit is not None and v > vif_limit:
            hits.setdefault(f, []).append((f"VIF {v:.2f} > {vif_limit:g}", f"VIF > {vif_limit:g}"))
    for f, v in (variances or {}).items():
        if v == 0:
            hits.setdefault(f, []).append(("variance 0 on train", "zero variance"))
    rows = []
    for f in info:
        if f in hits:
            kind, p_value, effect = info[f]
            reasons, rules = zip(*hits[f], strict=True)
            rows.append((f, "; ".join(reasons), "; ".join(rules), kind, p_value, effect))
    return pd.DataFrame(rows, columns=COLUMNS)
