import pandas as pd

from churnguard.core.offers import OfferBook
from churnguard.stages.stage8_reporting.lists import TOP20_COLUMNS, campaign_sizes, onboarding_list, with_offers
from churnguard.stages.stage8_reporting.report import markdown_table, render_run_report

BOOK = OfferBook.load()


def _risk():
    return pd.DataFrame(
        {
            "rank": [1, 2, 3],
            "customer_id": ["A", "B", "C"],
            "churn_probability": [0.9, 0.5, 0.2],
            "risk_tier": ["HIGH", "HIGH", "MEDIUM"],
            "shap_top_reasons": [
                [{"feature": "complain", "label": "Filed a complaint", "value": 1, "shap": 0.4}],
                [{"feature": "day_since_last_order", "label": "Days since last order: 9", "value": 9, "shap": 0.2}],
                [],
            ],
        }
    )


def test_with_offers_adds_reasons_rule_and_expected_loss():
    out = with_offers(_risk(), BOOK, loss_eur=150.0)
    assert list(out[list(TOP20_COLUMNS)].columns) == list(TOP20_COLUMNS)
    assert out["rule_id"].tolist() == ["R01", "R03", "R99"]
    assert out["reason_1"].tolist() == ["Filed a complaint", "Days since last order: 9", ""]
    assert out["expected_loss_eur"].tolist() == [135.0, 75.0, 30.0]


def test_campaign_sizes():
    sizes = campaign_sizes(with_offers(_risk(), BOOK, loss_eur=150.0))
    assert sizes.to_dict("records") == [
        {
            "rule_id": "R01",
            "action": "Service recovery call within 48 h, before any discount",
            "customers": 1,
            "total_offer_cost_eur": 0.0,
            "cost_basis": "assumption, config/offers.yaml",
        },
        {
            "rule_id": "R03",
            "action": "Win-back email with a 10 % voucher",
            "customers": 1,
            "total_offer_cost_eur": 15.0,
            "cost_basis": "assumption, config/offers.yaml",
        },
        {
            "rule_id": "R99",
            "action": "Nurture email sequence",
            "customers": 1,
            "total_offer_cost_eur": 2.0,
            "cost_basis": "assumption, config/offers.yaml",
        },
    ]


def test_empty_lists_keep_their_columns():
    empty = _risk().iloc[0:0]
    out = with_offers(empty, BOOK, loss_eur=150.0)
    assert list(out[list(TOP20_COLUMNS)].columns) == list(TOP20_COLUMNS) and out.empty
    assert campaign_sizes(out).empty
    onboarding = onboarding_list(pd.DataFrame({"customer_id": ["N1"], "tenure_months": [0.0]}), BOOK)
    assert onboarding["rule_id"].tolist() == ["R02"]


def test_run_report_renders_each_stage_block_and_the_waiting_note():
    manifests = {
        "stage6-batch_scoring": {
            "stage": "stage6-batch_scoring",
            "status": "completed",
            "level": "ok",
            "duration_ms": 1200,
            "inputs": [],
            "outputs": [],
            "metrics": {"scored": 262},
            "warnings": [],
            "steps": [],
            "next": [],
        }
    }
    text = render_run_report(
        "20270119-101500_scoring_51aa0f3c",
        manifests,
        alerts=[],
        waiting_note="waiting for labels: first results after 2027-02-18",
        cohorts=None,
    )
    assert text.startswith("# Run 20270119-101500_scoring_51aa0f3c")
    assert "## stage6-batch_scoring" in text and "waiting for labels: first results after 2027-02-18" in text
    assert "Alerts: none" in text
    cohorts = pd.DataFrame({"cohort": ["runs/a/"], "recall": [0.72]})
    text = render_run_report("r", {}, alerts=[{"message": "A7 critical: x"}], waiting_note=None, cohorts=cohorts)
    assert "- A7 critical: x" in text and "## Cohort performance" in text
    assert markdown_table(cohorts).splitlines() == ["| cohort | recall |", "| --- | --- |", "| runs/a/ | 0.72 |"]
