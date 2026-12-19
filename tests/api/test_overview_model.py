import pytest

from churnguard.api import files
from churnguard.api.bodies import model, overview
from churnguard.core import results

pytestmark = [pytest.mark.db, pytest.mark.data]


def test_overview_results_block_is_the_readme_builder(console_reader):
    body = overview.overview_body(console_reader)
    from churnguard.api.reader import jsonable

    assert body["results"] == jsonable(results.collect(console_reader.conn, console_reader.paths))


def test_latest_scoring_card_equals_the_run_manifests(console_reader):
    body = overview.overview_body(console_reader)["latest_scoring"]
    row = console_reader.one(
        "SELECT run_dir FROM batch_runs WHERE run_type = 'scoring' AND status = 'completed' "
        "ORDER BY completed_at DESC, batch_run_id LIMIT 1"
    )
    folder = console_reader.paths.base / row["run_dir"]
    m = files.manifests(folder)
    s6, s8 = m["stage6-batch_scoring"]["metrics"], m["stage8-reporting"]["metrics"]
    assert body["run_id"] == files.run_id_of(row["run_dir"])
    assert body["scored"] == s6["scored"] and body["onboarding"] == s6["onboarding"]
    assert body["tiers"] == {"HIGH": s6["high"], "MEDIUM": s6["medium"], "LOW": s6["low"]}
    assert body["call_list"] == s8["call_list"] and body["expected_loss_eur"] == s8["expected_loss_eur"]
    assert body["alerts"] == files.read_json(folder / "stage7-monitoring" / "alerts.json")
    assert body["loss_per_customer_eur"] == 150


def test_overview_stage_cards_come_from_the_project_manifests(console_reader, project_ids):
    body = overview.overview_body(console_reader)
    assert [s["number"] for s in body["stages"]] == list(range(9))
    eda = next(s for s in body["stages"] if s["name"] == "stage2-eda")
    folder = console_reader.paths.base / "runs" / body["project_run_id"] / "stage2-eda"
    want = len(files.read_csv(folder / "numeric_tests.csv")) + len(files.read_csv(folder / "categorical_tests.csv"))
    assert eda["tested_columns"] == want


def test_model_body_is_the_production_row_with_shap(console_reader):
    body = model.model_body(console_reader)
    prod = console_reader.one("SELECT version, decision_threshold FROM model_versions WHERE stage = 'production'")
    assert body["production"]["version"] == prod["version"]
    assert body["production"]["decision_threshold"] == prod["decision_threshold"]
    assert len(body["shap"]["top"]) == model.SHAP_TOP
    values = [r["mean_abs_shap"] for r in body["shap"]["top"]]
    assert values == sorted(values, reverse=True)
    assert any(r["stage"] == "production" for r in body["registry"])
    assert all(e["message"] for e in body["registry_events"])


def test_trend_equals_the_view(console_reader):
    rows = console_reader.rows("SELECT share_high FROM v_churn_trend ORDER BY completed_at, batch_run_id")
    assert [r["share_high"] for r in model.trend_body(console_reader)["runs"]] == [r["share_high"] for r in rows]


def test_cohorts_are_completed_scoring_runs_only(console_reader):
    body = model.cohorts_body(console_reader)
    for c in body["cohorts"]:
        status = console_reader.scalar(
            "SELECT status::text FROM batch_runs WHERE batch_run_id = %s", (c["cohort_run_id"],)
        )
        assert status == "completed"
    graded = {c["as_of_date"] for c in body["cohorts"]}
    assert not graded & set(body["waiting"])
