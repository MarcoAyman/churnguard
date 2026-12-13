"""Cost report (val and test) and the fairness table (test) of stage 5."""

from __future__ import annotations

from collections.abc import Mapping, Sequence

import pandas as pd


def _num(value: float) -> float | int:
    return int(value) if float(value).is_integer() else float(value)


def cost_report(blocks: Mapping[str, Mapping], *, false_negative_eur: float) -> pd.DataFrame:
    """Rows val, test: split, cost_eur, nobody_flagged_eur (n_churned * FN cost), reduction_pct (2 decimals),
    business_cost_score."""
    rows = []
    for split in ("val", "test"):
        b = blocks[split]
        nobody = _num(b["n_churned"] * false_negative_eur)
        reduction = round((1 - b["cost_eur"] / nobody) * 100, 2) if nobody else 0.0
        rows.append(
            {
                "split": split,
                "cost_eur": b["cost_eur"],
                "nobody_flagged_eur": nobody,
                "reduction_pct": reduction,
                "business_cost_score": b["business_cost_score"],
            }
        )
    return pd.DataFrame(
        rows, columns=["split", "cost_eur", "nobody_flagged_eur", "reduction_pct", "business_cost_score"]
    )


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
