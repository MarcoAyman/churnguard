import io
import json

import pytest

from churnguard.core.db import connect
from churnguard.core.manifest import read_manifest
from churnguard.core.paths import Paths
from churnguard.core.runner import RunOptions, run_scoring
from ops_helpers import landed_customers_file, landed_outcomes_file

pytestmark = [pytest.mark.db, pytest.mark.data]
STAGE = "stage7-monitoring"


@pytest.fixture(scope="module")
def runs(promoted_model, settings):
    paths = Paths(work=promoted_model.work)
    opts = RunOptions(database="test", to_stage=7)
    scoring = run_scoring(
        landed_customers_file(settings, paths, as_of="2027-04-01", prefix="E5", bad_rows=6),
        opts,
        settings=settings,
        paths=paths,
        out=io.StringIO(),
    )
    labels = run_scoring(
        landed_outcomes_file(settings, paths, prefix="E5", scored_as_of="2027-04-01", observed_through="2027-05-01"),
        opts,
        settings=settings,
        paths=paths,
        out=io.StringIO(),
    )
    again = run_scoring(
        landed_outcomes_file(settings, paths, prefix="E5", scored_as_of="2027-04-01", observed_through="2027-05-02"),
        opts,
        settings=settings,
        paths=paths,
        out=io.StringIO(),
    )
    return scoring, labels, again, paths


def test_scoring_run_monitoring(runs, settings, test_db):
    scoring = runs[0]
    assert scoring.status == "completed"
    folder = scoring.run_dir / STAGE
    drift = (folder / "data_drift.csv").read_text().splitlines()
    assert len(drift) == 19 and drift[0].startswith("feature,kind,psi,status,n_rows")
    pred = json.loads((folder / "prediction_drift.json").read_text())
    assert pred["score_psi"]["status"] == "insufficient_data"  # 186 scored < 300
    alerts = json.loads((folder / "alerts.json").read_text())
    assert {a["rule"] for a in alerts} <= {"A3", "A4", "A5", "A6"}
    assert any(a["rule"] == "A5" and a["subject"] == "gender" for a in alerts)  # the planted 'Unknown' gender rows
    with connect(settings, "read", test_db) as conn:
        kinds = dict(
            conn.execute(
                "SELECT monitor::text, count(*) FROM monitor_results WHERE batch_run_id = %s GROUP BY 1",
                (scoring.batch_run_id,),
            ).fetchall()
        )
        summary = conn.execute(
            "SELECT max_psi_feature, drift_alert, alerts_raised FROM batch_runs WHERE batch_run_id = %s",
            (scoring.batch_run_id,),
        ).fetchone()
        alert_events = conn.execute(
            "SELECT count(*) FROM pipeline_events WHERE batch_run_id = %s AND step = 'alert' "
            "AND level IN ('warn', 'critical')",
            (scoring.batch_run_id,),
        ).fetchone()[0]
    assert kinds == {"data_drift": 18, "schema_drift": 13, "prediction_drift": 3}
    assert summary[0] is not None and summary[2] == len(alerts) == alert_events
    assert scoring.exit_code == (2 if alerts else 0)
    m = read_manifest(folder / "manifest.json")
    assert m["metrics"]["alerts"] == len(alerts) and m["next"][0]["stage"] == "stage8-reporting"
    ref = next(i for i in m["inputs"] if i.get("path", "").endswith("reference_profile.json"))
    assert ref["verified"] is True and len(ref["sha256"]) == 64


def test_labels_run_links_windows_and_grades_the_cohort(runs, settings, test_db):
    scoring, labels, _, paths = runs
    assert labels.status == "completed" and list(labels.levels) == [STAGE]
    m = read_manifest(labels.run_dir / STAGE / "manifest.json")
    assert (m["metrics"]["outcomes_loaded"], m["metrics"]["outcomes_skipped"]) == (221, 0)
    assert (m["metrics"]["linked"], m["metrics"]["unlinked"]) == (186, 35)
    with connect(settings, "read", test_db) as conn:
        perf = dict(
            conn.execute(
                "SELECT metric, status::text FROM monitor_results WHERE batch_run_id = %s AND "
                "monitor = 'performance' AND cohort_batch_run_id = %s",
                (labels.batch_run_id, scoring.batch_run_id),
            ).fetchall()
        )
        inactive = conn.execute(
            "SELECT count(*) FROM customers WHERE customer_id LIKE 'E5-%%' AND NOT is_active"
        ).fetchone()[0]
        churned = conn.execute(
            "SELECT count(*) FROM customer_outcomes o JOIN customers c USING (customer_id) "
            "WHERE c.customer_id LIKE 'E5-%%' AND o.churned"
        ).fetchone()[0]
        row = conn.execute(
            "SELECT rows_received, rows_loaded, outcomes_loaded, outcomes_skipped, as_of_date::text "
            "FROM batch_runs WHERE batch_run_id = %s",
            (labels.batch_run_id,),
        ).fetchone()
    assert perf["recall"] == "insufficient_data" and perf["n_churned"] == "none"  # fewer than 30 churners
    assert inactive == churned > 0
    assert row == (221, 221, 221, 0, "2027-05-01")
    cohort = (labels.run_dir / STAGE / "cohort_performance.csv").read_text().splitlines()
    assert cohort[0].startswith("cohort_batch_run_id,cohort,n_labelled,n_churned,tp,fp,fn,tn") and len(cohort) == 2
    assert (paths.processed_dir(labels.run_id) / "outcomes_2027-05-01.csv").exists()


def test_overlapping_windows_are_skipped_not_failed(runs):
    again = runs[2]
    m = read_manifest(again.run_dir / STAGE / "manifest.json")
    assert again.status == "completed"
    assert m["metrics"]["outcomes_loaded"] == 0 and m["metrics"]["outcomes_skipped"] == 221


def test_an_outcomes_file_without_a_column_is_rejected(promoted_model, settings):
    paths = Paths(work=promoted_model.work)
    paths.incoming_dir.mkdir(parents=True, exist_ok=True)
    path = paths.incoming_dir / "outcomes_2027-05-09.csv"
    path.write_text("customer_id,churn_date\nE5-1,\n")
    result = run_scoring(path, RunOptions(database="test", to_stage=7), settings=settings, paths=paths)
    assert result.status == "failed" and result.failed_stage == STAGE and result.exit_code == 1
    assert (paths.rejected_dir / "outcomes_2027-05-09.csv").exists() and not path.exists()
