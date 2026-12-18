"""Monthly drops. State in data/sim/ (state.json + population.parquet + pool.parquet), files to landing/incoming/
written as .tmp then renamed (the watcher skips .tmp). Month 0 writes customers_<start>.csv. Month k >= 1 first
draws the outcomes of the window that began at drop k-1 (outcomes_<as_of_k>.csv, using the scenario recorded at
drop k-1), removes leavers, ages the survivors, adds joiners, then writes customers_<as_of_k>.csv with planted
bad rows."""

from __future__ import annotations

import json
import os
import secrets
import shutil
from datetime import date, timedelta
from pathlib import Path

import numpy as np
import pandas as pd

from churnguard.core.config import Settings, load_model_config, load_pipeline_config, load_settings
from churnguard.core.paths import Paths
from churnguard.simulator.population import age, draw_churn, joiners, start_population
from churnguard.simulator.scenarios import SCENARIOS, apply_drop_scenario, hazard, rename_for

STATE_FORMAT = "churnguard.sim_state/1"
# Planted contract failures, cycled. Range failures only: an unseen category (the design's "unknown gender")
# would raise A5 in every steady month, and steady must stay all none.
BAD_KINDS = (("city_tier", 4), ("tenure_months", -1.0), ("satisfaction_score", 6))


def _write_atomic(frame: pd.DataFrame, path: Path) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    frame.to_csv(tmp, index=False)
    os.replace(tmp, path)
    return path


def _raw(frame: pd.DataFrame, mapping: dict, renames: dict) -> pd.DataFrame:
    """Canonical population columns to the raw source names of config/model.yaml mapping."""
    out = pd.DataFrame({mapping["id"]: frame["customer_id"].tolist()})
    for raw_name, canonical in mapping["columns"].items():
        out[raw_name] = frame[canonical].tolist()
    return out.rename(columns=renames)


def _bad_rows(active: pd.DataFrame, share: float, tag: str, month: int, rng: np.random.Generator) -> pd.DataFrame:
    n = max(1, int(len(active) * share))
    bad = active.iloc[rng.integers(0, len(active), n)].copy().reset_index(drop=True)
    for j in range(n):
        col, value = BAD_KINDS[j % len(BAD_KINDS)]
        bad.loc[j, col] = value
    bad["customer_id"] = [f"{tag}-BAD{month}-{j}" for j in range(n)]
    return bad


def _pool_rows(settings: Settings, database: str, splits: list[str]) -> tuple[pd.DataFrame, dict]:
    """The held-out customers of the dataset in use (simulator.pool_splits) and the train medians of the gate
    fields."""
    from churnguard.core.db import connect
    from churnguard.core.training_rows import dataset_in_use, load_frame

    held_out = [s for s in splits if s != "train"]
    if not held_out or held_out != list(splits):
        raise ValueError(f"simulator.pool_splits must name val and/or test, never train: {splits!r}")
    with connect(settings, "app", settings.database(database)) as conn:
        frame = load_frame(conn, dataset_in_use(conn))
    train = frame[frame["split"] == "train"]
    medians = {c: float(train[c].median()) for c in ("tenure_months", "order_count")}
    return frame[frame["split"].isin(held_out)].drop(columns=["split"]).reset_index(drop=True), medians


def reset(paths: Paths) -> None:
    shutil.rmtree(paths.sim_dir, ignore_errors=True)


def simulate_next_month(
    scenario: str, *, settings: Settings | None, paths: Paths, database: str = "main"
) -> list[Path]:
    """Write the next month's files (oldest first) and return their paths."""
    if scenario not in SCENARIOS:
        raise ValueError(f"unknown scenario {scenario!r}; one of {SCENARIOS}")
    sim = load_pipeline_config(paths.pipeline_config).section("simulator")
    mapping = load_model_config(paths.model_config).mapping
    state_path, pop_path = paths.sim_dir / "state.json", paths.sim_dir / "population.parquet"
    written: list[Path] = []
    if not state_path.exists():
        settings = settings or load_settings()
        pool_rows, medians = _pool_rows(settings, database, list(sim["pool_splits"]))
        tag = secrets.token_hex(2)  # new ids per reset, so a reset never collides with old rows
        rng = np.random.default_rng(sim["seed"])
        pop = start_population(pool_rows, medians, copies=sim["copies"], tag=tag, rng=rng, fill=sim["fill"])
        state = {
            "format": STATE_FORMAT,
            "tag": tag,
            "seed": sim["seed"],
            "month": 0,
            "as_of": sim["start_date"],
            "scenarios": [scenario],
            "medians": medians,
        }
        paths.sim_dir.mkdir(parents=True, exist_ok=True)
        pool_rows.to_parquet(paths.sim_dir / "pool.parquet")  # joiner profiles, with the label column churn
    else:
        state = json.loads(state_path.read_text(encoding="utf-8"))
        pop = pd.read_parquet(pop_path)
        rng = np.random.default_rng([state["seed"], state["month"] + 1])
        prev_as_of = date.fromisoformat(state["as_of"])
        as_of = prev_as_of + timedelta(days=sim["cadence_days"])
        active = pop[pop["active"]]
        churned = draw_churn(active, hazard(state["scenarios"][-1], active, sim), rng)
        offsets = rng.integers(0, sim["cadence_days"], len(active))
        churn_day = [prev_as_of + timedelta(days=int(d)) for d in offsets]
        outcomes = pd.DataFrame(
            {
                "customer_id": active["customer_id"],
                "churn_date": [d.isoformat() if c else "" for d, c in zip(churn_day, churned, strict=True)],
                "observed_through": as_of.isoformat(),
            }
        )
        written.append(_write_atomic(outcomes, paths.incoming_dir / f"outcomes_{as_of.isoformat()}.csv"))
        pop.loc[churned[churned].index, "active"] = False
        month = state["month"] + 1
        survivors = age(pop[pop["active"]], rng, sim["aging"])
        # joiner profiles with the gate fields treated exactly like the start population (simulator.fill)
        pool = start_population(
            pd.read_parquet(paths.sim_dir / "pool.parquet"),
            state["medians"],
            copies=1,
            tag=state["tag"],
            rng=rng,
            fill=sim["fill"],
        )
        new = joiners(
            pool,
            active[churned],
            mix=sim["joiner_mix"],
            per_leaver=sim["joiners_per_leaver"],
            tag=state["tag"],
            month=month,
            rng=rng,
        )
        pop = pd.concat([pop[~pop["active"]], survivors, new[pop.columns]], ignore_index=True)
        state.update(month=month, as_of=as_of.isoformat(), scenarios=[*state["scenarios"], scenario])
    active = pop[pop["active"]].reset_index(drop=True)
    drop = apply_drop_scenario(scenario, active, rng, sim)
    drop = pd.concat(
        [drop, _bad_rows(active, sim["bad_row_share"], state["tag"], state["month"], rng)], ignore_index=True
    )
    written.append(
        _write_atomic(
            _raw(drop, mapping, rename_for(scenario, sim)), paths.incoming_dir / f"customers_{state['as_of']}.csv"
        )
    )
    pop.to_parquet(pop_path.with_name("population.parquet.tmp"))
    os.replace(pop_path.with_name("population.parquet.tmp"), pop_path)
    state_path.with_name("state.json.tmp").write_text(json.dumps(state, indent=2), encoding="utf-8")
    os.replace(state_path.with_name("state.json.tmp"), state_path)
    return written
