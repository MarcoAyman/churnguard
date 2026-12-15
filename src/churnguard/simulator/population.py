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


def is_scoreable(frame: pd.DataFrame) -> pd.Series:
    """The scoring DB's is_scoreable: tenure_months >= 1 and order_count >= 1 (else ONBOARDING, never scored)."""
    return (frame["tenure_months"] >= 1) & (frame["order_count"] >= 1)


JOINER_MIXES = ("like_for_like", "onboarding")


def joiners(
    pool: pd.DataFrame,
    leavers: pd.DataFrame,
    *,
    mix: str,
    per_leaver: float,
    tag: str,
    month: int,
    rng: np.random.Generator,
) -> pd.DataFrame:
    """round(per_leaver x leavers) new customers from the pool's profiles (with their source label), ids
    '<tag>-J<month>-<i>'.
    like_for_like: each leaver is replaced by a comparable new customer, a fresh draw from the pool rows with the
      same source_churn and the same scoreable/onboarding status, keeping the source profile (tenure included).
      Pool rows without a tenure have no status and are never drawn.
    onboarding: random pool profiles at tenure 0 (ONBOARDING for one drop, scoreable the next)."""
    if mix not in JOINER_MIXES:
        raise ValueError(f"simulator.joiner_mix must be one of {JOINER_MIXES}, not {mix!r}")
    n = round(per_leaver * len(leavers))
    if mix == "onboarding":
        picks = pool.iloc[rng.integers(0, len(pool), n)].copy().reset_index(drop=True)
        picks["tenure_months"] = 0.0
    else:
        templates = (
            leavers if n == len(leavers) else leavers.iloc[rng.choice(len(leavers), n, replace=n > len(leavers))]
        )
        candidates = pool[pool["tenure_months"].notna()].reset_index(drop=True)
        churn, status = candidates["source_churn"].to_numpy(), is_scoreable(candidates).to_numpy()
        rows = []
        for c, st in zip(templates["source_churn"], is_scoreable(templates), strict=True):
            options = np.flatnonzero((churn == c) & (status == st))
            if not len(options):
                raise ValueError(f"no pool row with source_churn {c} and scoreable {st} to replace a leaver")
            rows.append(rng.choice(options))
        picks = candidates.iloc[rows].copy().reset_index(drop=True)
    picks["customer_id"] = [f"{tag}-J{month}-{i}" for i in range(n)]
    picks["active"] = True
    picks["joined_month"] = month
    return picks
