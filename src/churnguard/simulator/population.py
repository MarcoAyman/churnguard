"""The simulated population (RESTRUCTURE_PLAN.md 6.7, decision: the 312 test customers drawn 3 times under new
ids). It reads only the test split (and the train medians for the fill), never the scoring tables."""

from __future__ import annotations

from collections.abc import Mapping

import numpy as np
import pandas as pd

from churnguard.core.contract.customers import INPUT_COLUMNS, RANGES

GATE_FILL = ("tenure_months", "order_count")
POP_COLUMNS = ["customer_id", "source_id", "source_churn", *INPUT_COLUMNS, "active", "joined_month"]
AGED = (
    ("day_since_last_order", True),
    ("order_count", True),
    ("coupon_used", True),
    ("cashback_amount", False),
    ("hour_spend_on_app", False),
)


def start_population(
    test_rows: pd.DataFrame, medians: Mapping[str, float], *, copies: int, tag: str, rng: np.random.Generator, fill: str
) -> pd.DataFrame:
    """copies x test rows, ids '<tag>-<copy>-<source id>'. Null gate fields (tenure_months, order_count) are filled
    with the train median (fill: median) or a draw from the non-null test values (fill: sample)."""
    frames = []
    for k in range(copies):
        f = test_rows.copy()
        f.insert(0, "source_id", f["customer_id"].astype(int))
        f["customer_id"] = [f"{tag}-{k}-{int(s)}" for s in f["source_id"]]
        frames.append(f)
    pop = pd.concat(frames, ignore_index=True).rename(columns={"churn": "source_churn"})
    for col in GATE_FILL:
        missing = pop[col].isna()
        if fill == "median":
            pop.loc[missing, col] = medians[col]
        elif fill == "sample":
            pool = test_rows[col].dropna().to_numpy()
            pop.loc[missing, col] = rng.choice(pool, int(missing.sum()))
        else:
            raise ValueError(f"simulator.fill must be median or sample, not {fill!r}")
    pop["active"] = True
    pop["joined_month"] = 0
    return pop[POP_COLUMNS]


def _step(series: pd.Series, low: float, high: float, rng: np.random.Generator, col: str, integer: bool) -> pd.Series:
    lo, hi = RANGES.get(col, (0, np.inf))
    moved = series + rng.uniform(low, high, len(series))
    if integer:
        moved = moved.round()
    return moved.clip(lo, hi).where(series.notna())


def age(pop: pd.DataFrame, rng: np.random.Generator, aging: Mapping) -> pd.DataFrame:
    """One month: tenure +1 for everyone; small random steps inside the contract ranges; rare complaint flips."""
    out = pop.copy()
    out["tenure_months"] = out["tenure_months"] + 1
    for col, integer in AGED:
        low, high = aging[col]
        out[col] = _step(out[col].astype(float), low, high, rng, col, integer)
    flip = rng.random(len(out)) < aging["complain_flip"]
    out.loc[flip, "complain"] = 1 - out.loc[flip, "complain"]
    return out


def draw_churn(pop: pd.DataFrame, hazard: np.ndarray, rng: np.random.Generator) -> pd.Series:
    """True when the customer churns in the window that starts at this drop."""
    return pd.Series(rng.random(len(pop)) < hazard, index=pop.index)


def joiners(pool: pd.DataFrame, n: int, *, tag: str, month: int, rng: np.random.Generator) -> pd.DataFrame:
    """n new customers sampled from the pool's profiles (with their source label), tenure 0: ONBOARDING for one
    drop, scoreable the next."""
    picks = pool.iloc[rng.integers(0, len(pool), n)].copy().reset_index(drop=True)
    picks["customer_id"] = [f"{tag}-J{month}-{i}" for i in range(n)]
    picks["tenure_months"] = 0.0
    picks["active"] = True
    picks["joined_month"] = month
    return picks
