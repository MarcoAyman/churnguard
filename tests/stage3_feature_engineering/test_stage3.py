import hashlib
import json

import pandas as pd
import pytest

from churnguard.core.manifest import read_manifest
from churnguard.core.paths import REPO_ROOT
from churnguard.stages.stage3_feature_engineering.bundle import FeatureBundle

pytestmark = [pytest.mark.db, pytest.mark.data]


@pytest.fixture(scope="module")
def stage3(training_run_factory):
    result, _ = training_run_factory(3)
    return result.run_dir / "stage3-feature_engineering"


def test_fitted_values_are_the_audited_ones(stage3):
    fitted = json.loads((stage3 / "fitted_transforms.json").read_text())
    assert fitted["imputer"]["medians"] == {
        "tenure_months": 8.0,
        "warehouse_to_home": 13.0,
        "hour_spend_on_app": 2.0,
        "order_amount_hike_from_last_year": 14.0,
        "order_count": 1.0,
        "day_since_last_order": 3.0,
    }
    assert fitted["complain_rates"] == {"0": 0.09578544061302682, "1": 0.33007334963325186}
    assert fitted["warehouse_log_median"] == 2.6390573296152584 and fitted["address_iqr_cap"] == 9.5


def test_model_inputs_keep_the_split_order_and_the_pinned_hash(stage3):
    names = json.loads((REPO_ROOT / "tests/golden/v1.0.0/feature_names.json").read_text())["feature_names"]
    fs = json.loads((stage3 / "feature_set.json").read_text())
    assert fs["names"] == names and fs["n"] == 38
    train = pd.read_parquet(stage3 / "model_inputs_train.parquet")
    assert train.shape == (1453, 40) and list(train.columns[:2]) == ["customer_id", "churn"]
    assert not train["customer_id"].is_monotonic_increasing
    x = train[names].to_numpy(dtype="float64")
    assert hashlib.sha256(x.tobytes()).hexdigest()[:16] == "81610685f4579b8a"
    m = read_manifest(stage3 / "manifest.json")
    assert m["metrics"]["x_train_sha16"] == "81610685f4579b8a"
    assert {c["name"]: c["status"] for c in m["checks"]}["x_train_hash"] == "pass"


def test_engineered_files_and_bundle_reload(stage3):
    eng = pd.read_parquet(stage3 / "engineered_val.parquet")
    assert eng.shape == (312, 34)
    bundle = FeatureBundle.load(stage3 / "feature_bundle.json")
    assert len(bundle.feature_names) == 38
    assert len(pd.read_csv(stage3 / "decisions.csv")) == 35
    dictionary = pd.read_csv(stage3 / "feature_dictionary.csv").set_index("feature")
    assert len(dictionary) == 17 and "9.5" in dictionary.loc["platform_embeddedness_score", "fitted_parameter"]
    tests = pd.read_csv(stage3 / "engineered_feature_tests.csv").set_index("feature")
    assert len(tests) == 17 and tests.index[tests["constant"]].tolist() == ["order_value_declining_flag"]


def test_engineered_feature_stats_are_published(stage3, settings, test_db):
    from churnguard.core.db import connect

    with connect(settings, "app", test_db) as conn:
        n = conn.execute(
            "SELECT count(*) FROM feature_stats WHERE kind = 'engineered' AND decision = 'keep_engineered'"
        ).fetchone()[0]
    assert n == 17


def test_the_18_raw_feature_stats_rows_get_their_decision(stage3, settings, test_db):
    from churnguard.core.db import connect

    with connect(settings, "app", test_db) as conn:
        rows = dict(
            conn.execute(
                "SELECT feature, decision FROM feature_stats WHERE kind IN ('numeric', 'categorical') "
                "AND decision_reason IS NOT NULL"
            ).fetchall()
        )
    assert len(rows) == 18 and rows["complain"] == "target_encode" and rows["gender"] == "one_hot"
    assert rows["city_tier"] == "passthrough" and rows["tenure_months"] == "scale"
    out = next(o for o in read_manifest(stage3 / "manifest.json")["outputs"] if o.get("table") == "feature_stats")
    assert out["rows_written"] == 35
