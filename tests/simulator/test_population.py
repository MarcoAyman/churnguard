import numpy as np
import pandas as pd

from churnguard.core.config import load_pipeline_config
from churnguard.core.contract.customers import INPUT_COLUMNS
from churnguard.simulator.population import age, draw_churn, joiners, start_population
from churnguard.simulator.scenarios import apply_drop_scenario, hazard, rename_for
from fakes import CUSTOMER_ROW

SIM = load_pipeline_config().section("simulator")
MEDIANS = {"tenure_months": 8.0, "order_count": 1.0}


def _test_rows(n=10):
    rows = pd.DataFrame([{"customer_id": 50000 + i, **CUSTOMER_ROW, "churn": i % 2} for i in range(n)])
    rows.loc[0, "tenure_months"] = np.nan
    rows.loc[1, "tenure_months"] = 0.0
    rows.loc[2::4, ["city_tier", "tenure_months"]] = [3, 12.0]  # some silent_decay targets
    return rows


def _pop(n=10):
    return start_population(_test_rows(n), MEDIANS, copies=1, tag="t", rng=np.random.default_rng(1), fill="median")


def test_start_population_copies_and_fills():
    pop = start_population(_test_rows(), MEDIANS, copies=3, tag="t1", rng=np.random.default_rng(1), fill="median")
    assert len(pop) == 30 and pop["customer_id"].is_unique
    assert pop["customer_id"].iloc[0] == "t1-0-50000" and pop["customer_id"].iloc[10] == "t1-1-50000"
    assert pop["tenure_months"].iloc[0] == 8.0 and pop[["tenure_months", "order_count"]].notna().all().all()
    assert set(pop.columns) >= {"source_id", "source_churn", "active", *INPUT_COLUMNS}


def test_sample_fill_draws_observed_values():
    pop = start_population(_test_rows(), MEDIANS, copies=1, tag="t", rng=np.random.default_rng(1), fill="sample")
    assert pop["tenure_months"].iloc[0] in set(_test_rows()["tenure_months"].dropna())


def test_age_keeps_values_valid():
    pop = _pop()
    older = age(pop, np.random.default_rng(2), SIM["aging"])
    assert (older["tenure_months"] == pop["tenure_months"] + 1).all()
    assert (older["day_since_last_order"].dropna() >= 0).all() and (older["cashback_amount"] >= 0).all()
    assert (older["hour_spend_on_app"].dropna().between(0, 24)).all()
    assert (older["order_count"] == older["order_count"].round()).all()


def test_churn_follows_the_hazard():
    pop = _pop()
    h = hazard("steady", pop, SIM)
    churned = draw_churn(pop, h, np.random.default_rng(3))
    scoreable = (pop["tenure_months"] >= 1) & (pop["order_count"] >= 1)
    if SIM["hazard"]["churner"] == 1.0:
        assert churned[scoreable & (pop["source_churn"] == 1)].all()
    if SIM["hazard"]["stayer"] == 0.0:
        assert not churned[pop["source_churn"] == 0].any()
    assert (h[~scoreable.to_numpy()] == SIM["hazard"]["onboarding"]).all()


def test_joiners_are_onboarding_with_new_ids():
    new = joiners(_pop(), 4, tag="t", month=2, rng=np.random.default_rng(4))
    assert new["customer_id"].tolist() == ["t-J2-0", "t-J2-1", "t-J2-2", "t-J2-3"]
    assert (new["tenure_months"] == 0).all() and new["active"].all() and (new["joined_month"] == 2).all()


def test_scenarios():
    pop = _pop(100)
    drifted = apply_drop_scenario("data_drift", pop, np.random.default_rng(5), SIM)
    s = SIM["scenarios"]["data_drift"]
    assert (drifted["preferred_payment_mode"] == "BNPL").sum() == round(100 * s["bnpl_share"])
    assert (drifted["preferred_payment_mode"] == "COD").sum() >= round(100 * s["cod_share"])
    assert drifted["tenure_months"].mean() < pop["tenure_months"].mean()
    assert apply_drop_scenario("steady", pop, np.random.default_rng(5), SIM).equals(pop)
    decay = hazard("silent_decay", pop, SIM)
    target = (
        (pop["tenure_months"] >= SIM["scenarios"]["silent_decay"]["min_tenure"])
        & (pop["complain"] == 0)
        & (pop["city_tier"] == 3)
        & (pop["source_churn"] == 0)
    )
    assert target.any() and (decay[target.to_numpy()] == SIM["scenarios"]["silent_decay"]["hazard"]).all()
    assert rename_for("broken_file", SIM) == {"OrderCount": "Order_Count"} and rename_for("steady", SIM) == {}
