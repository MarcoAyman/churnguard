"""Optional Optuna re-tune (port of V1:src/ml/training/trainer.py:69-213, OptunaTuner).

TPESampler(seed), MedianPruner(startup, warmup), StratifiedKFold(n_folds, shuffle, seed). The objective is the
mean recall at predict() over the folds; a fold scores 0 when its precision is below the floor; each fold is
reported to the pruner. Changed from v1: the feature bundle is refit on each fold's train rows (no leak from the
fold's val rows), and the search space comes from config.
"""

from __future__ import annotations

from collections.abc import Mapping

import numpy as np
import pandas as pd
import xgboost as xgb
from sklearn.metrics import precision_score, recall_score
from sklearn.model_selection import StratifiedKFold

from churnguard.stages.stage3_feature_engineering.bundle import FeatureBundle


def _suggest(trial, space: Mapping) -> dict:
    params = {}
    for name, spec in space.items():
        if spec["type"] == "int":
            params[name] = trial.suggest_int(name, int(spec["low"]), int(spec["high"]))
        elif spec["type"] == "float":
            params[name] = trial.suggest_float(
                name, float(spec["low"]), float(spec["high"]), log=bool(spec.get("log", False))
            )
        else:
            raise ValueError(f"tune space {name}: unknown type {spec['type']!r}")
    return params


def _folds(train: pd.DataFrame, feature_section: Mapping, n_folds: int, seed: int) -> list[tuple]:
    """Per fold: (X_fit, y_fit, X_val, y_val, scale_pos_weight) with the bundle fitted on the fold's train rows."""
    y = train["churn"].to_numpy(int)
    skf = StratifiedKFold(n_splits=n_folds, shuffle=True, random_state=seed)
    out = []
    for fit_idx, val_idx in skf.split(np.zeros(len(y)), y):
        fit_rows, val_rows = train.iloc[fit_idx], train.iloc[val_idx]
        bundle = FeatureBundle.fit(feature_section, fit_rows)
        y_fit = y[fit_idx]
        spw = float((y_fit == 0).sum() / (y_fit == 1).sum())
        out.append((bundle.transform(fit_rows), y_fit, bundle.transform(val_rows), y[val_idx], spw))
    return out


def tune_hyperparameters(
    train: pd.DataFrame, feature_section: Mapping, tune: Mapping, fixed: Mapping, *, n_jobs: int
) -> dict:
    """train = the raw train split in split order (customer_id, inputs, churn).
    Returns {'params': best space params + fixed, 'best_value', 'n_trials', 'n_pruned', 'trials':
    [{'number', 'value', 'state', 'params', 'folds_below_floor'}]}. Each fold:
    FeatureBundle.fit(feature_section, fold_train), X = bundle.transform(...), scale_pos_weight from the fold's
    labels. Optuna logging set to WARNING."""
    import optuna

    optuna.logging.set_verbosity(optuna.logging.WARNING)
    seed = int(tune["seed"])
    floor = float(tune["precision_floor"])
    folds = _folds(train, feature_section, int(tune["n_folds"]), seed)

    def objective(trial) -> float:
        params = {**_suggest(trial, tune["space"]), **fixed}
        recalls: list[float] = []
        below = 0
        for fold_idx, (x_fit, y_fit, x_val, y_val, spw) in enumerate(folds):
            model = xgb.XGBClassifier(**params, scale_pos_weight=spw, n_jobs=n_jobs).fit(x_fit, y_fit)
            pred = model.predict(x_val)
            precision = precision_score(y_val, pred, zero_division=0)
            recall = recall_score(y_val, pred, zero_division=0)
            below += int(precision < floor)
            trial.set_user_attr("folds_below_floor", below)
            recalls.append(0.0 if precision < floor else float(recall))
            trial.report(float(np.mean(recalls)), fold_idx)
            if trial.should_prune():
                raise optuna.exceptions.TrialPruned()
        return float(np.mean(recalls))

    study = optuna.create_study(
        direction="maximize",
        sampler=optuna.samplers.TPESampler(seed=seed),
        pruner=optuna.pruners.MedianPruner(
            n_startup_trials=int(tune["pruner_startup_trials"]), n_warmup_steps=int(tune["pruner_warmup_steps"])
        ),
    )
    study.optimize(objective, n_trials=int(tune["n_trials"]), show_progress_bar=False)
    best = study.best_trial
    trials = [
        {
            "number": t.number,
            "value": None if t.value is None else float(t.value),
            "state": t.state.name,
            "params": dict(t.params),
            "folds_below_floor": int(t.user_attrs.get("folds_below_floor", 0)),
        }
        for t in study.trials
    ]
    return {
        "params": {**best.params, **fixed},
        "best_value": float(best.value),
        "n_trials": len(study.trials),
        "n_pruned": sum(1 for t in trials if t["state"] == "PRUNED"),
        "trials": trials,
    }
