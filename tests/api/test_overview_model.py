import pytest

from churnguard.api import files
from churnguard.api.bodies import model, monitoring, overview, risk
from churnguard.core import results

pytestmark = [pytest.mark.db, pytest.mark.data]


def test_a_cohort_reference_carries_the_counts_it_rests_on():
    ref = {
        "set": "test_scoreable",
        "recall": 0.42,
        "precision": 0.36,
        "n_samples": 186,
        "n_churned": 19,
        "flagged": 22,
        "true_positives": 8,
        "f1": 0.39,
    }
    assert model.reference_fields(ref) == {
        "ref_recall": 0.42,
        "ref_precision": 0.36,
        "ref_n_samples": 186,
        "ref_n_churned": 19,
        "ref_flagged": 22,
        "ref_true_positives": 8,
    }
    assert model.reference_fields(None) == dict.fromkeys(model.reference_fields({}), None)


@pytest.mark.parametrize(
    ("recall", "precision", "want"),
    [
        ("warning", "none", "warning"),
        ("none", "critical", "critical"),
        ("insufficient_data", "none", "insufficient_data"),
        ("none", "none", "none"),
        (None, None, None),
    ],
)
def test_a_cohort_takes_the_worse_of_its_two_grades(recall, precision, want):
    assert model.worst_grade(recall, precision) == want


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
    assert body["scored"] == s6["scored"] and body["onboarding"] == s8["onboarding"]
    assert body["onboarding"] == risk.risk_body(console_reader)["tiers"]["ONBOARDING"]  # the two screens agree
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
    for card in body["stages"]:  # each card carries its manifest's warnings, word for word
        run = body["project_run_id"] if card["number"] <= 5 else None
        if run is None:
            continue
        manifest = files.read_json(console_reader.paths.base / "runs" / run / card["name"] / "manifest.json")
        assert card["warnings"] == manifest.get("warnings", [])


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


def test_model_body_drops_shap_when_the_file_differs_from_the_registry_manifest(console_reader, monkeypatch):
    """The SHAP fallback is shown only when shap_summary.json matches the sha256 the registry manifest lists."""
    monkeypatch.setattr(model.files, "file_sha", lambda path: "0" * 64)
    assert model.model_body(console_reader)["shap"] is None


def test_registry_sha_reads_dict_and_plain_entries(tmp_path):
    (tmp_path / "manifest.json").write_text('{"files": {"a.json": {"sha256": "aa"}, "b.json": "bb"}}')
    assert model.registry_sha(tmp_path, "a.json") == "aa"
    assert model.registry_sha(tmp_path, "b.json") == "bb"
    assert model.registry_sha(tmp_path, "c.json") is None
    assert model.registry_sha(tmp_path / "missing", "a.json") is None


def test_overview_names_the_run_that_trained_the_production_model(console_reader):
    body = overview.overview_body(console_reader)["model"]
    prod = console_reader.one(
        "SELECT m.version, m.trained_by_run_id::text AS batch, b.run_dir FROM model_versions m "
        "JOIN batch_runs b ON b.batch_run_id = m.trained_by_run_id WHERE m.stage = 'production'"
    )
    assert body == {
        "version": prod["version"],
        "trained_by_run_id": files.run_id_of(prod["run_dir"]),
        "trained_by_batch_run_id": prod["batch"],
    }


def test_trend_equals_the_view(console_reader):
    rows = console_reader.rows("SELECT share_high FROM v_churn_trend ORDER BY completed_at, batch_run_id")
    body = model.trend_body(console_reader)["runs"]
    assert [r["share_high"] for r in body] == [r["share_high"] for r in rows]
    for r in body:
        version = console_reader.scalar(
            "SELECT m.version FROM batch_runs b JOIN model_versions m ON m.model_version_id = b.model_version_id "
            "WHERE b.run_dir = %s",
            (f"runs/{r['run_id']}/",),
        )
        assert r["model_version"] == version


def test_cohorts_are_completed_scoring_runs_only(console_reader):
    body = model.cohorts_body(console_reader)
    for c in body["cohorts"]:
        status = console_reader.scalar(
            "SELECT status::text FROM batch_runs WHERE batch_run_id = %s", (c["cohort_run_id"],)
        )
        assert status == "completed"
    graded = {c["as_of_date"] for c in body["cohorts"]}
    assert not graded & set(body["waiting"])


def test_cohorts_carry_the_scoring_model_its_reference_and_the_grade(console_reader):
    """The test DB's single Run project has no earlier cohort to grade; on a database with graded cohorts (the main
    one has eight) every cohort is checked against model_versions and monitor_results."""
    body = model.cohorts_body(console_reader)
    for c in body["cohorts"]:
        mv = console_reader.one(
            "SELECT m.version, m.metrics FROM v_cohort_performance v JOIN model_versions m "
            "ON m.model_version_id = v.model_version_id WHERE v.cohort_batch_run_id = %s",
            (c["cohort_run_id"],),
        )
        ref = mv["metrics"]["test_scoreable"]
        assert c["model_version"] == mv["version"]
        assert {k: c[f"ref_{k}"] for k in monitoring.REFERENCE_KEYS} == {k: ref[k] for k in monitoring.REFERENCE_KEYS}
        grades = {
            r["metric"]: r["status"]
            for r in console_reader.rows(
                "SELECT DISTINCT ON (metric) metric, status::text AS status FROM monitor_results "
                "WHERE monitor = 'performance' AND cohort_batch_run_id = %s AND metric IN ('recall', 'precision') "
                "ORDER BY metric, result_id DESC",
                (c["cohort_run_id"],),
            )
        }
        assert (c["recall_status"], c["precision_status"]) == (grades.get("recall"), grades.get("precision"))
        assert c["status"] == model.worst_grade(c["recall_status"], c["precision_status"])
