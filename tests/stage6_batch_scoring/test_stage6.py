import io
import json

import pandas as pd
import pytest

from churnguard.core.db import connect
from churnguard.core.manifest import read_manifest
from churnguard.core.paths import Paths
from churnguard.core.runner import RunOptions, run_scoring
from ops_helpers import landed_customers_file, split_rows

pytestmark = [pytest.mark.db, pytest.mark.data]
STAGE = "stage6-batch_scoring"


@pytest.fixture(scope="session")
def scored(promoted_model, settings):
    paths = Paths(work=promoted_model.work)
    path = landed_customers_file(settings, paths, as_of="2027-01-19", prefix="D13", bad_rows=6)
    out = io.StringIO()
    result = run_scoring(path, RunOptions(database="test", to_stage=6), settings=settings, paths=paths, out=out)
    return result, out.getvalue(), paths, path


def test_the_funnel(scored, settings, test_db):
    result, text, _, _ = scored
    assert result.status == "completed", text
    m = read_manifest(result.run_dir / STAGE / "manifest.json")["metrics"]
    assert (m["rows_received"], m["rows_quarantined"], m["rows_loaded"]) == (227, 6, 221)
    assert (m["onboarding"], m["cooldown_skipped"], m["eligible"], m["scored"]) == (35, 0, 186, 186)
    assert m["high"] + m["medium"] + m["low"] == 186
    with connect(settings, "read", test_db) as conn:
        row = conn.execute(
            "SELECT rows_received, rows_quarantined, rows_loaded, customers_scored, high_count, "
            "source_sha256 IS NOT NULL, as_of_date::text FROM batch_runs WHERE batch_run_id = %s",
            (result.batch_run_id,),
        ).fetchone()
    assert row[:4] == (227, 6, 221, 186) and row[4] == m["high"] and row[5] and row[6] == "2027-01-19"


def test_every_prediction_has_a_snapshot_reasons_and_an_sql_tier(scored, settings, test_db):
    result = scored[0]
    with connect(settings, "read", test_db) as conn:
        rows = conn.execute(
            "SELECT features_snapshot, shap_top_reasons, churn_probability >= threshold_used, "
            "risk_tier::text FROM predictions WHERE batch_run_id = %s",
            (result.batch_run_id,),
        ).fetchall()
    assert len(rows) == 186
    for snap, reasons, over, tier in rows:
        assert len(snap) == 19 and "imputed" in snap and 0 <= len(reasons) <= 3
        assert (tier == "HIGH") == over


def test_live_scores_match_the_training_test_probabilities(scored, promoted_model, settings, test_db):
    """Rows whose gate fields were not null in the source go through the CSV, the contract and Postgres unchanged,
    so their live probability equals stage 5's (the median-filled rows are covered by test_scorer.py)."""
    result = scored[0]
    want = pd.read_parquet(promoted_model.training.run_dir / "stage5-evaluation_registry" / "test_predictions.parquet")
    want = want.set_index("customer_id")["probability"]
    rows, _ = split_rows(settings)
    clean = set(rows.loc[rows[["tenure_months", "order_count"]].notna().all(axis=1), "customer_id"].astype(int))
    with connect(settings, "read", test_db) as conn:
        got = dict(
            conn.execute(
                "SELECT customer_id, churn_probability FROM predictions WHERE batch_run_id = %s", (result.batch_run_id,)
            ).fetchall()
        )
    compared = 0
    for cid, p in got.items():
        source = int(cid.split("-")[1])
        if source in clean:
            assert abs(p - float(want.loc[source])) < 1e-7, cid
            compared += 1
    assert compared == 159


def test_files_quarantine_and_the_moved_file(scored):
    result, text, paths, path = scored
    folder = result.run_dir / STAGE
    for name in (
        "landing_receipt.json",
        "contract_report.json",
        "quarantine_rows.csv",
        "load_summary.json",
        "eligibility.json",
        "model_used.json",
        "predictions.csv",
        "score_summary.json",
    ):
        assert (folder / name).exists(), name
    report = json.loads((folder / "contract_report.json").read_text())
    assert report["failures_per_check"] == {"city_tier:range": 2, "tenure_months:range": 2, "gender:allowed": 2}
    assert report["unseen_levels"] == {"gender": {"Unknown": 2}}
    assert "v_customer_ml_features" in json.loads((folder / "eligibility.json").read_text())["sql"]
    assert not path.exists() and (paths.processed_dir(result.run_id) / path.name).exists()
    assert "--- stage6-batch_scoring" in text and "predictions +186" in text
    m = read_manifest(folder / "manifest.json")
    assert m["next"] == [
        {
            "stage": "stage7-monitoring",
            "reads": [
                "predictions (this run)",
                "stage6-batch_scoring/contract_report.json",
                "stage6-batch_scoring/model_used.json",
                "models/registry/v3.0.0/reference_profile.json",
            ],
        }
    ]


def test_a_missing_column_rejects_the_file_and_fails_the_run(promoted_model, settings, test_db):
    paths = Paths(work=promoted_model.work)
    path = landed_customers_file(
        settings, paths, as_of="2027-01-20", prefix="D13M", bad_rows=0, drop_column="OrderCount"
    )
    out = io.StringIO()
    result = run_scoring(path, RunOptions(database="test", to_stage=6), settings=settings, paths=paths, out=out)
    assert result.status == "failed" and result.failed_stage == STAGE and result.exit_code == 1
    assert (paths.rejected_dir / path.name).exists()
    assert "missing column OrderCount" in (paths.rejected_dir / f"{path.name}.reason.txt").read_text()
    with connect(settings, "read", test_db) as conn:
        alert = conn.execute(
            "SELECT level::text, message FROM pipeline_events WHERE batch_run_id = %s AND "
            "step = 'validate' AND level = 'critical'",
            (result.batch_run_id,),
        ).fetchone()
        assert alert is not None and alert[1].startswith("A2 critical")
        assert (
            conn.execute(
                "SELECT failed_step FROM batch_runs WHERE batch_run_id = %s", (result.batch_run_id,)
            ).fetchone()[0]
            == "validate"
        )


def test_a_tampered_model_file_stops_the_run(promoted_model, settings, tmp_path):
    import shutil

    work = tmp_path / "work"
    shutil.copytree(promoted_model.work / "models", work / "models")
    (work / "models" / "registry" / "v3.0.0" / "model.ubj").write_bytes(b"tampered")
    paths = Paths(work=work)
    path = landed_customers_file(settings, paths, as_of="2027-01-21", prefix="D13T", bad_rows=0)
    result = run_scoring(
        path, RunOptions(database="test", to_stage=6), settings=settings, paths=paths, out=io.StringIO()
    )
    m = read_manifest(result.run_dir / STAGE / "manifest.json")
    assert result.status == "failed" and m["error"]["failed_step"] == "select_model"
    assert "model.ubj" in m["error"]["message"] and path.exists()
