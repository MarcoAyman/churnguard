"""Scenarios (RESTRUCTURE_PLAN.md 6.7; resend and overlap are cut). data_drift and broken_file change only the
drop file; silent_decay changes only the hazard of the window that starts at the drop."""

from __future__ import annotations

from collections.abc import Mapping

import numpy as np
import pandas as pd

SCENARIOS = ("steady", "data_drift", "silent_decay", "broken_file")


def hazard(name: str, pop: pd.DataFrame, sim: Mapping) -> np.ndarray:
    """Per-customer churn probability for the 30-day window that starts at this drop."""
    if name not in SCENARIOS:
        raise ValueError(f"unknown scenario {name!r}; one of {SCENARIOS}")
    h = sim["hazard"]
    scoreable = (pop["tenure_months"] >= 1) & (pop["order_count"] >= 1)
    base = np.where(pop["source_churn"] == 1, h["churner"], h["stayer"])
    out = np.where(scoreable, base, h["onboarding"]).astype(float)
    if name == "silent_decay":
        s = sim["scenarios"]["silent_decay"]
        target = (
            scoreable
            & (pop["tenure_months"] >= s["min_tenure"])
            & (pop["complain"] == 0)
            & (pop["city_tier"] == s["city_tier"])
            & (pop["source_churn"] == 0)
        )
        out = np.where(target, s["hazard"], out)
    return out


def apply_drop_scenario(name: str, drop: pd.DataFrame, rng: np.random.Generator, sim: Mapping) -> pd.DataFrame:
    if name != "data_drift":
        return drop
    s = sim["scenarios"]["data_drift"]
    out = drop.copy()
    n = len(out)
    halve = rng.random(n) < s["tenure_halved_share"]
    out.loc[halve, "tenure_months"] = np.floor(out.loc[halve, "tenure_months"] / 2)
    order = rng.permutation(n)
    n_bnpl, n_cod = round(n * s["bnpl_share"]), round(n * s["cod_share"])
    col = out.columns.get_loc("preferred_payment_mode")
    out.iloc[order[:n_bnpl], col] = "BNPL"
    out.iloc[order[n_bnpl : n_bnpl + n_cod], col] = "COD"
    out["day_since_last_order"] = out["day_since_last_order"] + s["extra_days_since_last_order"]
    return out


def rename_for(name: str, sim: Mapping) -> dict[str, str]:
    """Raw column renames for the drop file (broken_file: OrderCount -> Order_Count)."""
    return dict(sim["scenarios"]["broken_file"]["rename"]) if name == "broken_file" else {}
