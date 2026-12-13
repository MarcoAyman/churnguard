"""Cost report (val and test) and the fairness table (test) of stage 5."""

from __future__ import annotations

from collections.abc import Mapping, Sequence

import pandas as pd


def _num(value: float) -> float | int:
    return int(value) if float(value).is_integer() else float(value)


COST_COLUMNS = ["split", "subset", "weights", "model_cost", "nobody_churns_cost", "reduction_pct"]


def cost_report(blocks: Mapping[str, Mapping], *, cost: Mapping, legacy_cost: Mapping) -> pd.DataFrame:
    """Design 5.5: one row per split (val, test) x subset (all, scoreable: the '<split>_scoreable' block) x weights
    (cost, then legacy_cost, labelled '150/15' and '5/1' from the weights). model_cost = the block's cost_eur or
    business_cost_score; nobody_churns_cost = n_churned x the false-negative weight (nobody is flagged);
    reduction_pct = 1 - model / nobody, in %, 2 decimals."""
    rows = []
    for split in ("val", "test"):
        for subset, key in (("all", split), ("scoreable", f"{split}_scoreable")):
            b = blocks[key]
            for weights, model_key in ((cost, "cost_eur"), (legacy_cost, "business_cost_score")):
                nobody = _num(b["n_churned"] * weights["false_negative"])
                model = b[model_key]
                reduction = round((1 - model / nobody) * 100, 2) if nobody else 0.0
                label = f"{weights['false_negative']:g}/{weights['false_positive']:g}"
                rows.append((split, subset, label, model, nobody, reduction))
    return pd.DataFrame(rows, columns=COST_COLUMNS)


def fairness_table(frame: pd.DataFrame, groups: Sequence[str]) -> pd.DataFrame:
    """frame: test rows with the group columns, churn, flagged. One row per group level (groups in order, levels
    sorted): group, level, n, churned, flagged, recall (TP / churned), precision (TP / flagged, 0 when none)."""
    rows = []
    churn = frame["churn"].astype(int)
    flagged = frame["flagged"].astype(bool)
    for group in groups:
        for level in sorted(frame[group].dropna().unique()):
            sel = (frame[group] == level).to_numpy()
            c, f = churn[sel], flagged[sel]
            tp = int(((c == 1) & f).sum())
            n_churned, n_flagged = int(c.sum()), int(f.sum())
            rows.append(
                {
                    "group": group,
                    "level": level,
                    "n": int(sel.sum()),
                    "churned": n_churned,
                    "flagged": n_flagged,
                    "recall": tp / n_churned if n_churned else 0.0,
                    "precision": tp / n_flagged if n_flagged else 0.0,
                }
            )
    return pd.DataFrame(rows, columns=["group", "level", "n", "churned", "flagged", "recall", "precision"])
