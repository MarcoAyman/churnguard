import json

import numpy as np
import pandas as pd
import pytest
import xgboost as xgb

from churnguard.stages.stage4_training.explain import global_importance
from churnguard.stages.stage4_training.reference import PROFILE_FORMAT, ReferenceProfile


def _model():
    rng = np.random.default_rng(0)
    x = rng.normal(size=(800, 4))
    y = (x[:, 0] + 0.3 * x[:, 1] > 0).astype(int)
    model = xgb.XGBClassifier(n_estimators=20, max_depth=3, random_state=42, n_jobs=1).fit(x, y)
    return model, x


def test_global_importance_matches_pred_contribs_on_the_same_sample():
    model, x = _model()
    imp = global_importance(model.get_booster(), x, ["a", "b", "c", "d"], sample=500, seed=42)
    idx = np.random.RandomState(42).choice(800, 500, replace=False)
    contrib = model.get_booster().predict(xgb.DMatrix(x[idx], feature_names=["a", "b", "c", "d"]), pred_contribs=True)[
        :, :-1
    ]
    expected = np.abs(contrib).mean(axis=0)
    assert list(imp) == sorted(imp, key=imp.get, reverse=True)
    assert imp["a"] == pytest.approx(float(expected[0]), abs=1e-12)
    assert list(imp)[0] == "a"
    assert global_importance(model.get_booster(), x[:100], ["a", "b", "c", "d"], sample=500, seed=42)


def test_reference_profile_ignores_nulls_and_records_their_share():
    df = pd.DataFrame({"tenure_months": [1.0, 2.0, np.nan, 4.0, 5.0, np.nan], "gender": ["M", "F", "M", "M", "F", "M"]})
    prof = ReferenceProfile.fit(
        df, numeric=["tenure_months"], categorical=["gender"], bins=2, scores=np.array([0.1, 0.2, 0.9])
    )
    col = prof.columns["tenure_months"]
    assert col["null_share"] == pytest.approx(2 / 6) and abs(sum(col["shares"]) - 1.0) < 1e-12
    assert prof.columns["gender"]["shares"] == {"F": pytest.approx(1 / 3), "M": pytest.approx(2 / 3)}
    assert "__score__" in prof.columns and prof.n_rows == 6


def test_reference_profile_round_trip(tmp_path):
    df = pd.DataFrame({"x": np.arange(20, dtype=float), "c": ["a", "b"] * 10})
    prof = ReferenceProfile.fit(df, numeric=["x"], categorical=["c"], bins=4, scores=np.linspace(0, 1, 20))
    path = tmp_path / "reference_profile.json"
    prof.save(path)
    data = json.loads(path.read_text())
    assert data["format"] == PROFILE_FORMAT == "churnguard.reference_profile/1"
    assert ReferenceProfile.load(path).to_dict() == prof.to_dict()


def test_score_block_holds_n_mean_probability_and_flagged_share():
    df = pd.DataFrame({"x": np.arange(8, dtype=float)})
    scores = np.array([0.1, 0.2, 0.3, 0.6])
    prof = ReferenceProfile.fit(df, numeric=["x"], categorical=[], bins=2, scores=scores, threshold=0.3)
    score = prof.columns["__score__"]
    assert (score["n"], score["mean_probability"], score["flagged_share"]) == (4, pytest.approx(0.3), 0.5)


def test_no_bin_is_structurally_empty_on_tied_or_discrete_columns():
    rng = np.random.default_rng(0)
    df = pd.DataFrame(
        {
            "tenure_months": np.r_[np.zeros(300), rng.integers(1, 30, 700)].astype(float),
            "complain": np.r_[np.zeros(720), np.ones(280)],
            "city_tier": rng.choice([1, 1, 1, 1, 1, 1, 2, 3, 3, 3], 1000).astype(float),
        }
    )
    prof = ReferenceProfile.fit(df, numeric=list(df.columns), categorical=[], bins=10)
    for name in df.columns:
        assert min(prof.columns[name]["shares"]) > 0, name
