import numpy as np
import pandas as pd
import pytest

from churnguard.core.config import load_pipeline_config
from churnguard.core.contract.customers import INPUT_COLUMNS, scoreable_mask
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


def test_drop_fill_leaves_out_customers_without_a_gate_field():
    rows = _test_rows()
    rows.loc[3, "order_count"] = np.nan
    pop = start_population(rows, MEDIANS, copies=2, tag="t", rng=np.random.default_rng(1), fill="drop")
    assert len(pop) == 16 and pop[["tenure_months", "order_count"]].notna().all().all()
    assert not set(pop["source_id"]) & {50000, 50003}  # the null-tenure and the null-order-count customer
    assert (pop["tenure_months"] == 0).sum() == 2  # tenure 0 is a known value: kept, as onboarding
    with pytest.raises(ValueError, match="drop, median or sample"):
        start_population(rows, MEDIANS, copies=1, tag="t", rng=np.random.default_rng(1), fill="zero")


def test_age_keeps_values_valid():
    pop = _pop()
    older = age(pop, np.random.default_rng(2), SIM["aging"])
    assert (older["tenure_months"] == pop["tenure_months"] + 1).all()
    assert (older["day_since_last_order"].dropna() >= 0).all() and (older["cashback_amount"] >= 0).all()
    assert (older["hour_spend_on_app"].dropna().between(0, 24)).all()
    assert (older["order_count"] == older["order_count"].round()).all()


def test_churn_follows_the_source_label_for_everyone():
    pop = _pop()
    assert ((pop["tenure_months"] == 0) & (pop["source_churn"] == 1)).any()  # an onboarding churner
    h = hazard("steady", pop, SIM)
    expected = np.where(pop["source_churn"] == 1, SIM["hazard"]["churner"], SIM["hazard"]["stayer"])
    assert (h == expected).all()  # no onboarding override: tenure-0 churners leave during onboarding
    churned = draw_churn(pop, h, np.random.default_rng(3))
    if SIM["hazard"]["churner"] == 1.0:
        assert churned[pop["source_churn"] == 1].all()
    if SIM["hazard"]["stayer"] == 0.0:
        assert not churned[pop["source_churn"] == 0].any()


def _pool(n=40):
    pool = _test_rows(n).rename(columns={"churn": "source_churn"})
    pool.insert(1, "source_id", pool["customer_id"].astype(int))
    pool.loc[[4, 5], "tenure_months"] = 0.0  # onboarding rows with both labels (row 1 is one too)
    pool.loc[7, "tenure_months"] = 30.0
    return pool


def test_like_for_like_joiners_replace_each_leaver_with_a_comparable_customer():
    pool, leavers = _pool(), _pop(10).iloc[[1, 2, 3, 4]]
    assert SIM["joiner_mix"] == "like_for_like"
    new = joiners(pool, leavers, mix="like_for_like", per_leaver=1.0, tag="t", month=2, rng=np.random.default_rng(4))
    assert new["customer_id"].tolist() == ["t-J2-0", "t-J2-1", "t-J2-2", "t-J2-3"]
    assert new["active"].all() and (new["joined_month"] == 2).all()
    assert new["source_churn"].tolist() == leavers["source_churn"].tolist()
    assert scoreable_mask(new).tolist() == scoreable_mask(leavers).tolist() == [False, True, True, True]
    sources = pool.set_index("source_id")
    for _, row in new.iterrows():  # the source profile is kept, tenure included
        assert row["tenure_months"] == sources.loc[row["source_id"], "tenure_months"]
        assert row["cashback_amount"] == sources.loc[row["source_id"], "cashback_amount"]
    assert new["tenure_months"].notna().all()  # pool rows without a tenure have no status and are never drawn


def test_onboarding_joiners_start_at_tenure_zero():
    new = joiners(
        _pool(), _pop().iloc[:3], mix="onboarding", per_leaver=1.0, tag="t", month=1, rng=np.random.default_rng(4)
    )
    assert len(new) == 3 and (new["tenure_months"] == 0).all() and (new["joined_month"] == 1).all()


def test_scenarios():
    pop = _pop(100)
    drifted = apply_drop_scenario("data_drift", pop, np.random.default_rng(5), SIM)
    s = SIM["scenarios"]["data_drift"]
    assert (drifted["preferred_payment_mode"] == "BNPL").sum() == round(100 * s["bnpl_share"])
    assert (drifted["preferred_payment_mode"] == "COD").sum() >= round(100 * s["cod_share"])
    assert drifted["tenure_months"].mean() < pop["tenure_months"].mean()
    tenured = pop["tenure_months"] >= 1  # halved as max(1, floor(t / 2)): nobody turns onboarding
    assert (drifted.loc[tenured, "tenure_months"] >= 1).all()
    assert drifted.loc[~tenured, "tenure_months"].equals(pop.loc[~tenured, "tenure_months"])
    assert (drifted["tenure_months"] < pop["tenure_months"]).any()
    assert s["extra_days_since_last_order"] == 0
    assert drifted["day_since_last_order"].equals(pop["day_since_last_order"])  # an acquisition-mix shift only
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
