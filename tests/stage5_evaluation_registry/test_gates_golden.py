import json

import pandas as pd
import pytest

from churnguard.stages.stage5_evaluation_registry.evaluate import cost_report, fairness_table
from churnguard.stages.stage5_evaluation_registry.gates import evaluate_gates
from churnguard.stages.stage5_evaluation_registry.golden import GoldenMismatch, compare_golden, golden_block
from churnguard.stages.stage5_evaluation_registry.model_card import render_model_card

GATES = {"auc_roc_gte": 0.85, "recall_gte": 0.80, "precision_gte": 0.60}
LEGACY = {"false_negative": 5, "false_positive": 1}
VAL = {"auc_roc": 0.9112612612612613, "recall": 0.8055555555555556, "precision": 0.6041666666666666}


def test_gates_pass_and_the_gap_is_only_a_warning():
    r = evaluate_gates(VAL, train_auc=0.9973544234876935, gates=GATES, warn_checks={"train_val_auc_gap_lt": 0.05})
    assert r["passed"] is True and [g["name"] for g in r["gates"]] == ["auc_roc", "recall", "precision"]
    assert r["warnings"] == [
        {
            "name": "train_val_auc_gap",
            "value": pytest.approx(0.08609316222643226, abs=1e-12),
            "limit": 0.05,
            "message": "train-val AUC gap 0.086 >= 0.05 (a WARN, not a gate)",
        }
    ]
    failed = evaluate_gates(
        {**VAL, "precision": 0.59}, train_auc=0.96, gates=GATES, warn_checks={"train_val_auc_gap_lt": 0.05}
    )
    assert failed["passed"] is False and failed["warnings"] == []


def test_cost_and_fairness():
    blocks = {
        "val": {"cost_eur": 1350, "business_cost_score": 60, "n_churned": 51},
        "val_scoreable": {"cost_eur": 1000, "business_cost_score": 40, "n_churned": 25},
        "test": {"cost_eur": 1995, "business_cost_score": 83, "n_churned": 50},
        "test_scoreable": {"cost_eur": 1200, "business_cost_score": 50, "n_churned": 25},
    }
    c = cost_report(blocks, cost={"false_negative": 150, "false_positive": 15}, legacy_cost=LEGACY)
    assert list(c.columns) == ["split", "subset", "weights", "model_cost", "nobody_churns_cost", "reduction_pct"]
    assert len(c) == 8
    row = c.set_index(["split", "subset", "weights"]).loc[("test", "all", "150/15")]
    assert (row["model_cost"], row["nobody_churns_cost"], row["reduction_pct"]) == (1995, 7500, 73.4)
    assert c.set_index(["split", "subset", "weights"]).loc[("val", "scoreable", "5/1"), "nobody_churns_cost"] == 125
    frame = pd.DataFrame(
        {"gender": ["Male", "Male", "Female", "Female"], "churn": [1, 0, 1, 0], "flagged": [True, True, False, True]}
    )
    f = fairness_table(frame, ["gender"])
    assert list(f.columns) == ["group", "level", "n", "churned", "flagged", "recall", "precision"]
    assert f.set_index("level").loc["Male", ["recall", "precision"]].tolist() == [1.0, 0.5]


def test_golden_compare(tmp_path):
    golden = {
        "version": "v9.0.0",
        "threshold": 0.25,
        "val": {"auc_roc": 0.9, "recall": 0.8, "precision": 0.6, "set": "val"},
        "test": {"auc_roc": 0.91, "recall": 0.8, "precision": 0.55},
    }
    path = tmp_path / "metrics.json"
    path.write_text(json.dumps(golden))
    ours = {
        "threshold": 0.25,
        "val": {"auc_roc": 0.9, "recall": 0.8, "precision": 0.6, "flagged": 3},
        "test": {"auc_roc": 0.91 + 1e-12, "recall": 0.8, "precision": 0.55},
    }
    check = compare_golden(ours, path, abs_tol=1e-8)
    assert check["compared"] == len(check["rows"]) == 7
    assert check["rows"][0] == {"metric": "threshold", "expected": 0.25, "actual": 0.25, "diff": 0.0, "pass": True}
    with pytest.raises(GoldenMismatch, match="test.precision missing"):
        compare_golden({**ours, "test": {"auc_roc": 0.91, "recall": 0.8}}, path, abs_tol=1e-8)
    with pytest.raises(GoldenMismatch, match="2 metrics differ from"):
        compare_golden({**ours, "threshold": 0.3, "test": {**ours["test"], "recall": 0.7}}, path, abs_tol=1e-8)
    block = golden_block("v9.0.0", "xgboost", 0.25, ours["val"], ours["test"], {"passed": True})
    assert list(block) == ["version", "algorithm", "threshold", "val", "test", "gates"]


CARD = dict(
    version="v3.0.0",
    trained_by="r1",
    metrics={"val": VAL, "test": VAL},
    threshold=0.38,
    medium_floor=0.23,
    leak="4,159 copies removed, 1,471 customers kept",
    attribution="Dataset: ...",
    top_features=["tenure_months"],
    stage="staging",
)


def test_model_card_lists_the_computed_limits():
    text = render_model_card(
        **{**CARD, "n_inputs": 38, "cost": {"false_negative": 150, "false_positive": 15}, "limits": ["limit A"]}
    )
    assert "- limit A" in text.split("## Limits")[1]


def test_model_card_takes_input_count_and_cost_from_the_caller():
    text = render_model_card(**{**CARD, "n_inputs": 41, "cost": {"false_negative": 200, "false_positive": 20}})
    assert "41 inputs" in text and "200 EUR per missed churner, 20 EUR per retention offer" in text
    assert "38 inputs" not in text and "150 EUR" not in text


def test_model_card_has_no_em_dash_and_names_the_leak():
    text = render_model_card(
        version="v3.0.0",
        trained_by="r1",
        n_inputs=38,
        cost={"false_negative": 150, "false_positive": 15},
        metrics={"val": VAL, "test": VAL},
        threshold=0.38,
        medium_floor=0.23,
        leak="4,159 copies removed, 1,471 customers kept",
        attribution="Dataset: ...",
        top_features=["tenure_months"],
        stage="staging",
    )
    assert text.startswith("# ChurnGuard model v3.0.0") and "4,159 copies removed" in text and "—" not in text
