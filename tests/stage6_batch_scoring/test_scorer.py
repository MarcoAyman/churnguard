from decimal import Decimal

import numpy as np
import pandas as pd
import pytest
import xgboost as xgb

from churnguard.core.contract.customers import INPUT_COLUMNS
from churnguard.stages.stage3_feature_engineering.bundle import FeatureBundle
from churnguard.stages.stage6_batch_scoring.scorer import live_frame, score_frame, score_in_chunks, snapshot


def test_live_frame_uses_the_training_dtypes():
    rows = pd.DataFrame(
        [
            {
                "customer_id": "C-1",
                "gender": "Male",
                "city_tier": 1,
                "marital_status": "Single",
                "preferred_payment_mode": "UPI",
                "preferred_login_device": "Computer",
                "preferred_order_cat": "Fashion",
                "tenure_months": Decimal("4.0"),
                "order_count": 2,
                "day_since_last_order": None,
                "hour_spend_on_app": Decimal("3.0"),
                "number_of_address": 2,
                "number_of_device_registered": 3,
                "coupon_used": 1,
                "cashback_amount": Decimal("150.25"),
                "order_amount_hike_from_last_year": Decimal("12.00"),
                "warehouse_to_home": Decimal("9.0"),
                "satisfaction_score": 3,
                "complain": True,
            }
        ]
    )
    frame = live_frame(rows)
    assert list(frame.columns) == ["customer_id", *INPUT_COLUMNS]
    assert frame["complain"].dtype == np.int64 and frame["city_tier"].dtype == np.int64
    assert frame["tenure_months"].dtype == np.float64 and np.isnan(frame.loc[0, "day_since_last_order"])
    snap = snapshot(frame.iloc[0])
    assert set(snap) == {*INPUT_COLUMNS, "imputed"} and snap["imputed"] == ["day_since_last_order"]
    assert snap["cashback_amount"] == 150.25 and snap["complain"] == 1


@pytest.mark.db
@pytest.mark.data
def test_live_scores_equal_the_stage5_test_predictions(training_run_factory):
    """The batch scorer reproduces the training-time test probabilities (same bundle, same booster)."""
    result, _ = training_run_factory(5)
    stage3 = result.run_dir / "stage3-feature_engineering"
    stage4 = result.run_dir / "stage4-training"
    stage5 = result.run_dir / "stage5-evaluation_registry"
    bundle = FeatureBundle.load(stage3 / "feature_bundle.json")
    booster = xgb.Booster()
    booster.load_model(str(stage4 / "model.ubj"))
    expected = pd.read_parquet(stage5 / "test_predictions.parquet")  # customer_id, churn, probability, ...
    from churnguard.core.config import load_settings
    from churnguard.core.db import connect
    from churnguard.core.manifest import read_manifest
    from churnguard.core.training_rows import load_frame

    s = load_settings()
    with connect(s, "app", s.test_db) as conn:
        # The dataset this run trained on (other tests load synthetic datasets into the same test DB).
        dataset = read_manifest(result.run_dir / "stage0-ingest" / "manifest.json")["inputs"][0]["sha256"]
        frame = load_frame(conn, dataset)
    test = frame[frame["split"] == "test"].drop(columns=["churn", "split"]).reset_index(drop=True)
    scored = score_frame(bundle, booster, live_frame(test), k=3)
    got = pd.Series(scored.probability, index=[int(c) for c in scored.customer_ids])
    want = expected.set_index("customer_id")["probability"]
    np.testing.assert_allclose(got.loc[want.index].to_numpy(), want.to_numpy(), rtol=0, atol=1e-7)
    assert all(len(r) <= 3 for r in scored.reasons) and len(scored.snapshots) == 312
    chunks = list(score_in_chunks(bundle, booster, live_frame(test), chunk_size=100, k=3))
    assert [len(c.customer_ids) for c in chunks] == [100, 100, 100, 12]
