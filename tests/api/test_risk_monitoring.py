import pytest

from churnguard.api import files
from churnguard.api.bodies import monitoring, risk
from churnguard.core.offers import OfferBook

pytestmark = [pytest.mark.db, pytest.mark.data]


def _latest(reader):
    row = reader.one(
        "SELECT run_dir, rows_received, rows_quarantined FROM batch_runs WHERE run_type = 'scoring' "
        "AND status = 'completed' ORDER BY completed_at DESC, batch_run_id LIMIT 1"
    )
    return row, reader.paths.base / row["run_dir"]


def test_risk_body_is_what_stage8_handed_to_sales(console_reader):
    body = risk.risk_body(console_reader)
    _, folder = _latest(console_reader)
    calls = files.read_csv(folder / "stage8-reporting" / "call_list.csv")
    s8 = files.manifests(folder)["stage8-reporting"]["metrics"]
    assert [r["customer_id"] for r in body["call_list"]] == [r["customer_id"] for r in calls]
    assert len(body["call_list"]) == s8["call_list"] == body["call_list_total"]["customers"]
    assert sum(r["expected_loss_eur"] for r in body["call_list"]) == pytest.approx(s8["expected_loss_eur"], abs=0.01)
    assert body["call_list"][0]["reasons"] == [calls[0][k] for k in ("reason_1", "reason_2", "reason_3") if calls[0][k]]
    assert body["campaigns"] == files.read_csv(folder / "stage8-reporting" / "campaign_sizes.csv")
    assert body["offer_rules"] == len(OfferBook.load(console_reader.paths.offers_config).rules)
    assert body["tiers"]["ONBOARDING"] == len(body["onboarding"]["customers"])


def test_monitoring_body_equals_the_stage7_files(console_reader):
    body = monitoring.monitoring_body(console_reader)
    row, folder = _latest(console_reader)
    drift = files.read_csv(folder / "stage7-monitoring" / "data_drift.csv")
    assert {r["feature"]: r["psi"] for r in body["drift"]} == {r["feature"]: r["psi"] for r in drift}
    assert body["alerts"] == files.read_json(folder / "stage7-monitoring" / "alerts.json")
    assert body["schema"] == files.read_csv(folder / "stage7-monitoring" / "schema_drift.csv")
    assert body["quarantine"]["rows_quarantined"] == row["rows_quarantined"]
    assert len(body["quarantine"]["rows"]) == min(row["rows_quarantined"], monitoring.QUARANTINE_ROWS)
    assert body["bands"]["psi"] == {"warning": 0.10, "critical": 0.20}
    ref = console_reader.scalar("SELECT metrics->'test_scoreable' FROM model_versions WHERE stage = 'production'")
    keys = ("recall", "precision", "n_samples", "n_churned", "flagged", "true_positives")
    assert body["reference"] == {k: ref[k] for k in keys}


def test_heartbeat_levels_are_the_highest_stage_level(console_reader, project_ids):
    beat = monitoring.monitoring_body(console_reader)["heartbeat"]
    assert len(beat["runs"]) <= monitoring.HEARTBEAT_RUNS
    failed = next(r for r in beat["runs"] if r["run_id"] == project_ids.failed_training)
    assert failed["level"] == "error"
    assert beat["completed"] >= 1 and beat["failed"] >= 1
