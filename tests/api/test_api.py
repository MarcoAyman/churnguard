import pytest
from fastapi.testclient import TestClient

from churnguard.api.main import create_app
from churnguard.core.paths import Paths

pytestmark = [pytest.mark.db, pytest.mark.data]

GOOD = {
    "customer_id": "API-1",
    "gender": "Male",
    "city_tier": 3,
    "marital_status": "Single",
    "preferred_payment_mode": "UPI",
    "preferred_login_device": "Mobile Phone",
    "preferred_order_cat": "Fashion",
    "tenure_months": 2,
    "order_count": 1,
    "day_since_last_order": 9,
    "hour_spend_on_app": 3,
    "number_of_address": 6,
    "number_of_device_registered": 4,
    "coupon_used": 1,
    "cashback_amount": 140.5,
    "order_amount_hike_from_last_year": 12,
    "warehouse_to_home": 25,
    "satisfaction_score": 2,
    "complain": 1,
}


@pytest.fixture(scope="module")
def client(promoted_model, settings):
    return TestClient(
        create_app(settings=settings, paths=Paths(work=promoted_model.work), database="test"),
        base_url="http://127.0.0.1",
    )


def test_health(client):
    r = client.get("/health")
    assert r.status_code == 200
    body = r.json()
    assert body["status"] == "ok" and body["model_version"] == "v3.0.2" and len(body["model_sha256"]) == 64


def test_predict_scores_and_tiers_in_sql(client):
    r = client.post("/predict", json=GOOD)
    assert r.status_code == 200
    body = r.json()
    assert 0 <= body["probability"] <= 1 and body["label"] == (body["probability"] >= body["threshold"])
    assert body["tier"] in ("HIGH", "MEDIUM", "LOW") and 0 < len(body["reasons"]) <= 3
    assert body["model_version"] == "v3.0.2" and body["customer_id"] == "API-1"


def test_predict_matches_the_batch_scorer(client, promoted_model):
    import pandas as pd

    from churnguard.core.contract.customers_schema import validate_customers
    from churnguard.stages.stage3_feature_engineering.bundle import FeatureBundle
    from churnguard.stages.stage6_batch_scoring.scorer import live_frame, score_frame

    folder = promoted_model.work / "models" / "registry" / "v3.0.2"
    import xgboost as xgb

    booster = xgb.Booster()
    booster.load_model(str(folder / "model.ubj"))
    valid = validate_customers(pd.DataFrame([GOOD])).valid
    want = float(
        score_frame(FeatureBundle.load(folder / "feature_bundle.json"), booster, live_frame(valid)).probability[0]
    )
    assert client.post("/predict", json=GOOD).json()["probability"] == pytest.approx(want, abs=1e-12)


def test_tenure_zero_is_onboarding(client):
    body = client.post("/predict", json={**GOOD, "tenure_months": 0}).json()
    assert body["tier"] == "ONBOARDING" and body["probability"] is None and body["reasons"] == []


def test_bad_input_gives_422_with_the_failed_checks(client):
    r = client.post("/predict", json={**GOOD, "city_tier": 4})
    assert r.status_code == 422
    assert r.json()["detail"]["failed_checks"] == [{"column": "city_tier", "check": "range", "value": "4.0"}]


def test_a_missing_field_gives_422(client):
    record = {k: v for k, v in GOOD.items() if k != "complain"}
    r = client.post("/predict", json=record)
    assert r.status_code == 422 and r.json()["detail"]["missing"] == ["complain"]


def test_health_is_503_without_a_verified_model(settings, tmp_path):
    app = create_app(settings=settings, paths=Paths(work=tmp_path), database="test")
    r = TestClient(app, base_url="http://127.0.0.1").get("/health")
    assert r.status_code == 503 and r.json()["broken"].startswith("model")
