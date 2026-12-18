"""Out-of-fold scores of the train split, for the monitoring reference.

The val split alone holds too few scoreable customers to fix a flagged share (v3.0.1: 4 of 151, a 95 % interval
of 1.0 % to 6.6 %). Every train row is scored here by a model that never saw it: StratifiedKFold(n_folds, shuffle,
seed), the feature bundle and scale_pos_weight refit on each fold's fit rows, the production hyperparameters. The
fold models stand in for the production model on rows it was fitted on; they change nothing in model.ubj.
"""

from __future__ import annotations

from collections.abc import Mapping

import numpy as np
import pandas as pd
import xgboost as xgb
from sklearn.model_selection import StratifiedKFold

from churnguard.stages.stage3_feature_engineering.bundle import FeatureBundle


def out_of_fold_scores(
    train: pd.DataFrame, feature_section: Mapping, params: Mapping, *, n_folds: int, seed: int, n_jobs: int
) -> np.ndarray:
    """train = the raw train split in split order (customer_id, inputs, churn). params = the production
    hyperparameters; their scale_pos_weight is replaced by each fold's own. Returns one float32 probability per
    row, in row order."""
    y = train["churn"].to_numpy(int)
    scores = np.zeros(len(y), dtype=np.float32)
    fixed = {k: v for k, v in params.items() if k != "scale_pos_weight"}
    skf = StratifiedKFold(n_splits=n_folds, shuffle=True, random_state=seed)
    for fit_idx, held_idx in skf.split(np.zeros(len(y)), y):
        fit_rows, held_rows = train.iloc[fit_idx], train.iloc[held_idx]
        bundle = FeatureBundle.fit(feature_section, fit_rows)
        y_fit = y[fit_idx]
        spw = float((y_fit == 0).sum() / (y_fit == 1).sum())
        model = xgb.XGBClassifier(**fixed, scale_pos_weight=spw, n_jobs=n_jobs).fit(bundle.transform(fit_rows), y_fit)
        scores[held_idx] = model.predict_proba(bundle.transform(held_rows))[:, 1]
    return scores
