"""The simulated population: the held-out customers (simulator.pool_splits, val and test) drawn `copies` times
under new ids. It reads only those splits (and the train medians for the median fill), never the scoring tables.

Steady has to be the population the monitoring reference describes, so two things are held to that:
- fill drop: a customer without a tenure or an order count is left out (gate_complete_mask), as in the monitoring
  references. A live file with a NULL gate field is quarantined, and filling it made a scoreable customer the
  training data has no counterpart for (v3.0.1: sources without a tenure, given a drawn tenure, were flagged 31 %
  against 9 % for the rest of the test split).
- pool_splits val and test: one split of 221 customers is a small draw (v3.0.1: 4 of 151 scoreable val customers
  flagged, 14 of 159 on test), and copying it 3 times hides that. Both held-out splits together sit closer to the
  population."""

from __future__ import annotations

from collections.abc import Mapping

import numpy as np
import pandas as pd

from churnguard.core.contract.customers import GATE_COLUMNS, INPUT_COLUMNS, RANGES, gate_complete_mask, scoreable_mask

GATE_FILL = GATE_COLUMNS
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
    """copies x pool rows, ids '<tag>-<copy>-<source id>'. Rows with a null gate field (tenure_months, order_count)
    are left out (fill: drop), or the field is filled with the train median (fill: median) or a draw from the
    non-null pool values (fill: sample)."""
    if fill == "drop":
        test_rows = test_rows[gate_complete_mask(test_rows)].reset_index(drop=True)
    frames = []
    for k in range(copies):
        f = test_rows.copy()
        f.insert(0, "source_id", f["customer_id"].astype(int))
        f["customer_id"] = [f"{tag}-{k}-{int(s)}" for s in f["source_id"]]
        frames.append(f)
    pop = pd.concat(frames, ignore_index=True).rename(columns={"churn": "source_churn"})
    for col in GATE_FILL:
        missing = pop[col].isna()
        if fill == "drop":
            continue
        if fill == "median":
            pop.loc[missing, col] = medians[col]
        elif fill == "sample":
            pool = test_rows[col].dropna().to_numpy()
            pop.loc[missing, col] = rng.choice(pool, int(missing.sum()))
        else:
            raise ValueError(f"simulator.fill must be drop, median or sample, not {fill!r}")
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
        churn, status = candidates["source_churn"].to_numpy(), scoreable_mask(candidates).to_numpy()
        rows = []
        for c, st in zip(templates["source_churn"], scoreable_mask(templates), strict=True):
            options = np.flatnonzero((churn == c) & (status == st))
            if not len(options):
                raise ValueError(f"no pool row with source_churn {c} and scoreable {st} to replace a leaver")
            rows.append(rng.choice(options))
        picks = candidates.iloc[rows].copy().reset_index(drop=True)
    picks["customer_id"] = [f"{tag}-J{month}-{i}" for i in range(n)]
    picks["active"] = True
    picks["joined_month"] = month
    return picks
