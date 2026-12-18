import json

import pandas as pd
import pytest

from churnguard.core.config import load_pipeline_config
from churnguard.core.contract.customers import scoreable_mask
from churnguard.core.paths import Paths
from churnguard.simulator.drops import reset, simulate_next_month

pytestmark = [pytest.mark.db, pytest.mark.data]
SIM = load_pipeline_config().section("simulator")


def test_first_drop_then_a_month_with_outcomes(settings, test_db, training_run_factory, tmp_path):
    training_run_factory(5)  # cached; stage 1 loaded training_rows
    paths = Paths(work=tmp_path)
    first = simulate_next_month("steady", settings=settings, paths=paths, database="test")
    assert [p.name for p in first] == [f"customers_{SIM['start_date']}.csv"]
    drop = pd.read_csv(first[0], dtype={"CustomerID": str})
    state = json.loads((paths.sim_dir / "state.json").read_text())
    tag = state["tag"]
    bad = drop["CustomerID"].str.contains("-BAD")
    # the pool: 442 held-out customers (val + test), 383 of them with a tenure and an order count (fill: drop)
    assert (SIM["pool_splits"], SIM["fill"]) == (["val", "test"], "drop")
    assert len(pd.read_parquet(paths.sim_dir / "pool.parquet")) == 442
    size = 383 * SIM["copies"]
    assert (~bad).sum() == size and bad.sum() == max(1, int(size * SIM["bad_row_share"]))
    assert drop.loc[~bad, "CustomerID"].str.startswith(f"{tag}-").all()
    assert drop.loc[~bad, ["Tenure", "OrderCount"]].notna().all().all()  # no null gate field
    second = simulate_next_month("steady", settings=settings, paths=paths, database="test")
    assert [p.name for p in second] == ["outcomes_2027-02-18.csv", "customers_2027-02-18.csv"]
    outcomes = pd.read_csv(second[0], dtype=str, keep_default_na=False)
    assert list(outcomes.columns) == ["customer_id", "churn_date", "observed_through"]
    assert (outcomes["observed_through"] == "2027-02-18").all() and len(outcomes) == size
    assert outcomes["churn_date"].loc[lambda s: s != ""].between("2027-01-19", "2027-02-17").all()
    churned = set(outcomes.loc[outcomes["churn_date"] != "", "customer_id"])
    nxt = pd.read_csv(second[1], dtype={"CustomerID": str})
    assert not churned & set(nxt["CustomerID"])
    assert nxt["CustomerID"].str.contains(f"{tag}-J1-").sum() == round(SIM["joiners_per_leaver"] * len(churned))
    pop = pd.read_parquet(paths.sim_dir / "population.parquet")
    left, new = pop[pop["customer_id"].isin(churned)], pop[pop["joined_month"] == 1]
    status = lambda f: list(zip(f["source_churn"], scoreable_mask(f), strict=True))  # noqa: E731
    assert sorted(status(new)) == sorted(status(left))  # like for like: same label and scoreable/onboarding mix
    assert new[["tenure_months", "order_count"]].notna().all().all()  # gate fields as in the start population
    assert not list(paths.incoming_dir.glob("*.tmp"))
    assert json.loads((paths.sim_dir / "state.json").read_text())["scenarios"] == ["steady", "steady"]
    reset(paths)
    assert not paths.sim_dir.exists()


def test_broken_file_renames_the_column(settings, test_db, training_run_factory, tmp_path):
    training_run_factory(5)
    paths = Paths(work=tmp_path)
    [path] = simulate_next_month("broken_file", settings=settings, paths=paths, database="test")
    header = path.read_text().splitlines()[0].split(",")
    assert "Order_Count" in header and "OrderCount" not in header
