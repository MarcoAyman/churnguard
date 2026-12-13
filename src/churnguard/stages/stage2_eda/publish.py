"""Copy the stage 2 test results into feature_stats (the dashboard's copy; the stage files are the truth)."""

from __future__ import annotations

import json

import pandas as pd
from psycopg.types.json import Jsonb

_SQL = """
INSERT INTO feature_stats (dataset_sha256, feature, kind, computed_on, test, statistic, p_value, effect_size_name,
                           effect_size, effect_band, churn_mean, stay_mean, narrative, details, computed_at)
VALUES (%s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, now())
ON CONFLICT (dataset_sha256, feature) DO UPDATE SET
    kind = EXCLUDED.kind, computed_on = EXCLUDED.computed_on, test = EXCLUDED.test, statistic = EXCLUDED.statistic,
    p_value = EXCLUDED.p_value, effect_size_name = EXCLUDED.effect_size_name, effect_size = EXCLUDED.effect_size,
    effect_band = EXCLUDED.effect_band, churn_mean = EXCLUDED.churn_mean, stay_mean = EXCLUDED.stay_mean,
    narrative = EXCLUDED.narrative, details = EXCLUDED.details, computed_at = now()
"""


def _details(row: pd.Series, keys: tuple[str, ...]) -> Jsonb:
    """The listed keys as plain JSON values (numpy scalars and lists made JSON-safe)."""
    out = {}
    for k in keys:
        if k in row.index:
            v = row[k]
            out[k] = v.item() if hasattr(v, "item") else v
    return Jsonb(json.loads(json.dumps(out, default=str)))


def upsert_feature_stats(
    conn, dataset_sha256: str, numeric: pd.DataFrame, categorical: pd.DataFrame, computed_on: str = "train"
) -> int:
    """INSERT ... ON CONFLICT (dataset_sha256, feature) DO UPDATE for 11 numeric rows (test 'mann_whitney',
    effect 'cohens_d') and 7 categorical rows (test 'chi2', effect 'cramers_v'); statistic, p_value, effect_size,
    effect_band, churn_mean, stay_mean (numeric only), narrative, details (Jsonb: skewness, n, n_missing,
    transform_suggestion, signal, outlier_pct or dof, n, n_levels, min_expected, low_expected, hotspot_levels,
    levels). Returns rows written (18). Caller commits."""
    rows = []
    for _, r in numeric.iterrows():
        rows.append(
            (
                dataset_sha256,
                r["feature"],
                "numeric",
                computed_on,
                "mann_whitney",
                float(r["mann_whitney_u"]),
                float(r["p_value"]),
                "cohens_d",
                float(r["cohens_d"]),
                r["d_band"],
                float(r["mean_churn"]),
                float(r["mean_stay"]),
                r["narrative"],
                _details(r, ("skewness", "n", "n_missing", "transform_suggestion", "signal", "outlier_pct")),
            )
        )
    for _, r in categorical.iterrows():
        rows.append(
            (
                dataset_sha256,
                r["feature"],
                "categorical",
                computed_on,
                "chi2",
                float(r["chi2"]),
                float(r["p_value"]),
                "cramers_v",
                float(r["cramers_v"]),
                r["v_band"],
                None,
                None,
                r["narrative"],
                _details(r, ("dof", "n", "n_levels", "min_expected", "low_expected", "hotspot_levels", "levels")),
            )
        )
    with conn.cursor() as cur:
        cur.executemany(_SQL, rows)
    return len(rows)
