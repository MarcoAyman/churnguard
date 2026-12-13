import numpy as np

from churnguard.core.config import load_model_config
from churnguard.stages.stage4_training.tune import tune_hyperparameters
from fakes import synthetic_customers

CFG = load_model_config()


def test_two_trials_are_deterministic_and_inside_the_space():
    train = synthetic_customers(n=300, churners=60, seed=3)
    rng = np.random.default_rng(3)
    train["preferred_payment_mode"] = rng.choice(["COD", "Credit Card", "Debit Card", "E wallet", "UPI"], 300)
    tune = {**CFG.section("stage4-training")["tune"], "n_trials": 2, "n_folds": 2}
    fixed = {"random_state": 42, "eval_metric": "logloss"}
    a = tune_hyperparameters(train, CFG.section("stage3-feature_engineering"), tune, fixed, n_jobs=1)
    b = tune_hyperparameters(train, CFG.section("stage3-feature_engineering"), tune, fixed, n_jobs=1)
    assert a == b
    assert set(a["params"]) == set(tune["space"]) | set(fixed)
    for name, spec in tune["space"].items():
        assert spec["low"] <= a["params"][name] <= spec["high"]
    assert a["n_trials"] == 2 and 0.0 <= a["best_value"] <= 1.0
    assert all(0 <= t["folds_below_floor"] <= tune["n_folds"] for t in a["trials"])
